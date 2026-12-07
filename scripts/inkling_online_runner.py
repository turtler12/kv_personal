"""Durable primary-host online pilot queue; standard-library only, no API keys.

Wait for staged QA, both native gates, and checkpoint readback; acquire the
shared post-QA flock and verify idle GPUs before starting owned containers.
Every measured interval excludes other GPU jobs. Only containers carrying this
run's exact ownership label are stopped. Profiles run in ascending context
length, preserving successful short results if a larger deployment OOMs.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import subprocess
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

IMAGE = "sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34"
PINS = {"mini": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", "small": "885d78bfca61a7e9a498e33cfa7ad35850533b8c"}
LENGTHS = (1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
CONTROL_LENGTHS = (1024, 8192, 32768, 65536, 131072, 262144)
GIB = 1024 ** 3


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def prerequisites(training, evaluation):
    """No GPU call until every upstream evidence condition is satisfied."""
    required = [evaluation / "status.json", training / "status.json", training / "ridge/index.json",
                training / "eval-release.json", *(training / "gates" / role / "gate.json" for role in PINS)]
    if not all(p.is_file() for p in required):
        return False, "waiting for staged QA, native gates and completed ridge"
    if read(evaluation / "status.json").get("stage") != "complete":
        return False, "staged evaluator has not released the GPUs"
    if read(training / "status.json").get("stage") != "complete":
        return False, "training readback not complete"
    index = read(training / "ridge/index.json")
    require(index.get("complete") is True and len(index["maps"]) == 288, "completed checkpoint lacks 288 maps")
    release = read(training / "eval-release.json")
    require(release.get("all_primary_gpus") is True and release.get("released_by") == "/root/native_fwd_capture"
            and release.get("index_sha256") == file_hash(training / "ridge/index.json"), "checkpoint release digest differs")
    for role, revision in PINS.items():
        gate = read(training / "gates" / role / "gate.json")
        require(gate.get("complete") is True and gate.get("pass") is True and gate.get("revision") == revision
                and gate.get("tp") == (1 if role == "mini" else 8), f"{role} native gate unresolved or model differs")
    return True, {"checkpoint_sha256": release["index_sha256"],
                  "gate_sha256": {role: file_hash(training / "gates" / role / "gate.json") for role in PINS},
                  "evaluation_sha256": file_hash(evaluation / "status.json")}


def plans(path):
    plan = read(path)
    require(plan["format"] == "inkling-packed-pilot-plan-v1" and plan["kind"] == "latency"
            and plan["plan_sha256"] == digest({k: v for k, v in plan.items() if k != "plan_sha256"}), "invalid frozen latency plan")
    require(Counter(len(j["boundary"]["input_ids"]) for j in plan["items"]) == Counter(dict.fromkeys(LENGTHS, 3)),
            "require three identical frozen source IDs at each daytime length through 256K")
    require(len({j["uid"] for j in plan["items"]}) == 24, "duplicate daytime IDs")
    result = {}
    for length in LENGTHS:
        items = [j for j in plan["items"] if len(j["boundary"]["input_ids"]) == length]
        for job in items:
            b = job["boundary"]
            require(b["input_ids_sha256"] == digest(b["input_ids"]) and b["native_head_tokens"] == 0
                    and b["native_suffix_tokens"] == 1 and b["mapped_context_tokens"] == length - 1,
                    "raw latency boundary changed")
        body = {"format": plan["format"], "kind": "latency", "items": items}
        result[length] = {**body, "plan_sha256": digest(body)}
    return result


def memory_budget(length):
    """Initial reservations from actual control capacity, not a claim of fit.

    Mini TP1: 17.64GiB weights, 43.77GiB KV / 480155 tokens.
    Small TP8: 45.67GiB weights/rank, 28.56GiB KV / 266770 tokens.
    Conservatively retain Mini TP1 KV rate even with sharded weights. Native
    startup and actual allocation telemetry decide whether each profile fits.
    """
    rates = {"mini": 43.77 / 480155, "small": 28.56 / 266770}
    return {role: math.ceil(max(1.0, rate * (length + 1) * 1.05 + .25) * 2) / 2 for role, rate in rates.items()}


def failure_kind(text):
    lowered = text.lower()
    if any(x in lowered for x in ("out of memory", "cuda error: out", "oomkilled", "free memory on device", "no available memory",
                                  "no available memory for the cache", "maximum number of tokens that can be stored in kv cache")):
        return "memory_capacity_failure"
    if any(x in lowered for x in ("geometry", "layout", "model/revision differs", "checkpoint", "stream", "head", "provenance")):
        return "geometry_or_provenance_blocker"
    return "deployment_or_execution_failure"


class Runner:
    def __init__(self, args):
        self.args, self.root = args, args.directory.resolve()
        self.config = read(self.root / "queue.json")
        self.training, self.evaluation = Path(self.config["training"]), Path(self.config["evaluation"])
        self.models = Path(self.config["models"])
        self.owner = self.config["owner"]
        require(self.config["image"] == IMAGE and self.config["max_active_seconds"] <= 7200, "unapproved image or online time budget")
        for name, sha in read(self.root / "inputs.json").items():
            require(file_hash(self.root / name) == sha, f"staged input/code changed: {name}")
        self.plans = plans(self.root / "latency-plan.json")
        self.owned = []
        self.results = []
        self.deadline = None
        ledger = self.root / "sample-ledger.json"
        self.samples = read(ledger) if ledger.exists() else {}
        self.control_ids = {self.plans[n]["items"][0]["uid"] for n in CONTROL_LENGTHS}
        require(set(self.config["native_small_control_ids"]) == self.control_ids,
                "native Small controls differ from the six predeclared IDs")

    def status(self, stage, **extra):
        value = {"stage": stage, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}
        write(self.root / "status.json", value)
        print(json.dumps(value), flush=True)

    def command(self, argv, *, timeout=60):
        result = subprocess.run(argv, text=True, capture_output=True, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f"command failed ({result.returncode}): {argv[:4]}: {result.stderr[-8000:]}")
        return result.stdout.strip()

    def inspect(self, identifier):
        return json.loads(self.command(["sudo", "-n", "docker", "inspect", identifier, "--format",
            '{"Id":{{json .Id}},"State":{{json .State}},"Labels":{{json .Config.Labels}}}']))

    def gpu_processes(self):
        raw = self.command(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"])
        return raw.splitlines() if raw else []

    def assert_owned_gpu_processes(self):
        # Host PID membership is checked against docker top, not names or a
        # claimed CUDA mask. Fail closed if a new unowned process appears.
        permitted = set()
        for job in self.owned:
            info = self.inspect(job["id"])
            if info["State"]["Running"]:
                rows = self.command(["sudo", "-n", "docker", "top", job["id"], "-eo", "pid"]).splitlines()[1:]
                permitted.update(row.strip() for row in rows)
        actual = self.gpu_processes()
        require(all(row.split(",")[0].strip() in permitted for row in actual), "unowned GPU job appeared during lease")
        return actual

    def stop_owned(self):
        for job in reversed(self.owned):
            info = self.inspect(job["id"])
            require(info["Id"] == job["id"] and info["Labels"].get("inkling.online.owner") == self.owner,
                    "container ownership changed; refusing to stop")
            if info["State"]["Running"]:
                self.command(["sudo", "-n", "docker", "stop", "--time", "20", job["id"]], timeout=40)
            job["final"] = self.inspect(job["id"])
            log = subprocess.run(["sudo", "-n", "docker", "logs", "--timestamps", job["id"]], capture_output=True, timeout=60)
            Path(job["log"]).write_bytes(log.stdout + log.stderr)
            write(Path(job["log"]).with_suffix(".json"), job)
        self.owned.clear()

    def launch(self, profile, role, *, tp=0, length=0, memory=None):
        tag = f"{self.owner}-{profile.name}-{role}"
        command = ["sudo", "-n", "docker", "run", "-d", "--name", tag,
                   "--label", "inkling.online.owner=" + self.owner, "--ipc=host", "--network=host",
                   "-v", f"{self.root / 'code'}:/work:ro", "-v", f"{self.models}:/models:ro",
                   "-v", f"{self.training}:/trained:ro", "-v", f"{self.root}:/result", "-w", "/work",
                   "-e", "PYTHONPATH=/work", "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1",
                   "-e", "OMP_NUM_THREADS=16" if role == "mapper" else "OMP_NUM_THREADS=4"]
        inside = "/result/profiles/" + profile.name
        module = ["-m", "kvt_vllm.inkling_online"]
        if role in PINS:
            command += ["--gpus", "all", "-e", "CUDA_VISIBLE_DEVICES=" + ",".join(map(str, range(tp)))]
            config = {"language_model_only": True, "kv_cache_memory_bytes": int(memory * GIB)}
            write(profile / f"{role}-engine.json", config)
            module += ["serve-native", "--role", role, "--directory", inside + "/shared", "--model", "/models/" + role.title(),
                       "--revision", PINS[role], "--tp", str(tp), "--max-model-len", str(length + 1),
                       "--batch-tokens", "1024", "--gpu-memory-utilization", "0.60" if role == "small" else "0.15",
                       "--engine-config", inside + f"/{role}-engine.json", "--port", "18521" if role == "mini" else "18522"]
        else:
            module += ["serve-mapped", "--directory", inside + "/shared", "--mini-url", "http://127.0.0.1:18521",
                       "--small-url", "http://127.0.0.1:18522", "--checkpoint", "/trained/ridge", "--device", "cpu", "--port", "18523"]
        command += ["--entrypoint", "python3", IMAGE, *module]
        job = {"name": tag, "role": role, "command": command, "log": str(profile / (role + ".log")), "started": time.time()}
        job["id"] = self.command(command, timeout=120)
        self.owned.append(job)
        write(profile / (role + "-launch.json"), job)
        return job

    def ready(self, job, port):
        deadline = min(self.deadline, time.monotonic() + 1200)
        while time.monotonic() < deadline:
            info = self.inspect(job["id"])
            if not info["State"]["Running"]:
                log = subprocess.run(["sudo", "-n", "docker", "logs", job["id"]], capture_output=True, text=True, timeout=60)
                raise RuntimeError("native startup exited: " + (log.stdout + log.stderr)[-16000:])
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2) as response:
                    value = json.load(response)
                profile = Path(job["log"]).parent
                receipt = profile / "shared" / job["role"] / "online-ready.json" if job["role"] in PINS else profile / "shared/online-ready.json"
                require(receipt.is_file() and value == read(receipt), "unexpected service instance on reserved port")
                # Reject a stale unrelated service that happened to own this port.
                if job["role"] in PINS:
                    require(value["role"] == job["role"] and value["identity"]["model_revision"] == PINS[job["role"]],
                            "unexpected native service on reserved port")
                return value
            except (urllib.error.URLError, TimeoutError):
                time.sleep(5)
        raise TimeoutError("service startup exceeded active lease budget or 20-minute limit")

    def measure(self, profile, plan, label, arms):
        path = profile / f"{label}-plan.json"
        write(path, plan)
        before = self.assert_owned_gpu_processes()
        command = ["sudo", "-n", "docker", "exec", self.owned[-1]["id"], "python3", "-m", "kvt_vllm.inkling_online", "measure",
                   "--url", "http://127.0.0.1:18523", "--plan", "/result/profiles/" + profile.name + "/" + path.name,
                   "--output", "/result/profiles/" + profile.name + "/" + label]
        for arm in arms:
            command += ["--arm", arm]
        job = plan["items"][0]
        keys = [arm + ":" + job["uid"] for arm in arms]
        require(not any(key in self.samples for key in keys), "sample already reserved; refusing duplicate evaluation")
        for arm, key in zip(arms, keys, strict=True):
            self.samples[key] = {"uid": job["uid"], "arm": arm, "profile": profile.name,
                                 "prompt_tokens": len(job["boundary"]["input_ids"]), "status": "reserved_before_client_launch"}
        write(self.root / "sample-ledger.json", self.samples)
        began = time.time()
        timeout = min(1800, max(1, self.deadline - time.monotonic()))
        try:
            with (profile / f"{label}.log").open("w") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
        finally:
            output = profile / label
            records = [read(p) for p in output.glob("*.json") if p.stem not in {"summary", "plan", "deployment"}]
            for arm, key in zip(arms, keys, strict=True):
                matched = [r for r in records if r.get("uid") == job["uid"] and r.get("arm") == arm]
                require(len(matched) <= 1, "duplicate actual evaluation response")
                if matched:
                    response = matched[0]
                    self.samples[key].update(status=response["status"], client_ttft_ms=response.get("client_ttft_ms"),
                        receipt_path=str(output), terminal_generation_observed=bool(response.get("receipt", {}).get("terminal")))
            write(self.root / "sample-ledger.json", self.samples)
        after = self.assert_owned_gpu_processes()
        record = {"command": command, "started": began, "elapsed_s": time.time() - began, "exit_code": result.returncode,
                  "gpu_processes_before": before, "gpu_processes_after": after}
        write(profile / f"{label}-job.json", record)
        require(result.returncode == 0, "measurement process failed; see preserved job log")
        summary = read(profile / label / "summary.json")
        if summary["successful"] != summary["attempts"]:
            failures = [read(p) for p in (profile / label).glob("*.json") if p.stem not in {"summary", "plan", "deployment"}]
            failures = [r for r in failures if r.get("status") != "ok"]
            write(profile / f"{label}-failures.json", failures)
            raise RuntimeError("actual online request failed: " + json.dumps(failures)[:16000])
        return summary

    def profile(self, length, mini_tp):
        path = self.root / "profiles" / f"n{length}-mini{mini_tp}"
        path.mkdir(parents=True)
        require(not (path / "attempt.json").exists(), "profile already attempted; no automatic retry")
        budget = memory_budget(length)
        result = {"length": length, "mini_tp": mini_tp, "small_tp": 8, "kv_gib_per_rank": budget,
                  "status": "running", "started": time.time()}
        write(path / "attempt.json", result)
        self.status("starting_profile", **result)
        try:
            require(not self.gpu_processes(), "unowned GPU work prevents this profile")
            small = self.launch(path, "small", tp=8, length=length, memory=budget["small"])
            self.ready(small, 18522)
            mini = self.launch(path, "mini", tp=mini_tp, length=length, memory=budget["mini"])
            self.ready(mini, 18521)
            mapper = self.launch(path, "mapper")
            deployment = self.ready(mapper, 18523)
            write(path / "deployment.json", deployment)
            self.status("measuring_profile", length=length, mini_tp=mini_tp)
            result["summaries"] = []
            for number, job in enumerate(self.plans[length]["items"]):
                arms = [arm for arm in ("mapped", "native-small") if arm + ":" + job["uid"] not in self.samples
                        and (arm == "mapped" or job["uid"] in self.control_ids)]
                if not arms:
                    continue
                body = {"format": "inkling-packed-pilot-plan-v1", "kind": "latency", "items": [job]}
                label = "smoke" if length == 1024 and number == 0 else "sample-" + str(number)
                result["summaries"].append(self.measure(path, {**body, "plan_sha256": digest(body)}, label, arms))
            result["status"] = "complete"
        except Exception as exc:
            result.update(status="failed", error=f"{type(exc).__name__}: {exc}", failure_kind=failure_kind(str(exc)))
        finally:
            self.stop_owned()
            result["elapsed_s"] = time.time() - result["started"]
            write(path / "attempt.json", result)
            self.results.append(result)
            write(self.root / "profiles.json", self.results)
        return result

    def run(self):
        process = (self.root / "process.lock").open("a")
        fcntl.flock(process, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.status("queued_after_staged_qa", evaluation=str(self.evaluation), training=str(self.training))
        while True:
            ready, proof = prerequisites(self.training, self.evaluation)
            if ready:
                break
            time.sleep(30)
        lease = Path(self.config["lease"]).open("a")
        self.status("waiting_for_postqa_lease")
        fcntl.flock(lease, fcntl.LOCK_EX)
        for _ in range(12):
            if not self.gpu_processes():
                break
            time.sleep(5)
        require(not self.gpu_processes(), "GPUs are occupied after lease acquisition; no unowned job will be evicted")
        # Recheck after the lease: completion alone never overrides ownership.
        ready, proof = prerequisites(self.training, self.evaluation)
        require(ready, "upstream proof changed while waiting for lease")
        write(self.root / "upstream-proof.json", proof)
        began = time.time()
        self.deadline = time.monotonic() + self.config["max_active_seconds"]
        write(self.root / "lease.json", {"owner": self.owner, "started": began, "device_count": 8,
                                        "max_active_seconds": self.config["max_active_seconds"]})
        try:
            for length in LENGTHS:
                if time.monotonic() >= self.deadline:
                    self.status("active_budget_exhausted", profiles=len(self.results))
                    break
                result = self.profile(length, 4)
                if (result["status"] == "failed" and result["failure_kind"] == "memory_capacity_failure"
                        and time.monotonic() < self.deadline):
                    result = self.profile(length, 8)
                if result["status"] == "failed" and result["failure_kind"] != "memory_capacity_failure":
                    self.status("blocked", length=length, **{k: result[k] for k in ("failure_kind", "error")})
                    return
            else:
                self.status("complete", profiles=len(self.results), successful_lengths=[r["length"] for r in self.results if r["status"] == "complete"])
        finally:
            self.stop_owned()
            seconds = time.time() - began
            write(self.root / "resource-accounting.json", {"active_wall_seconds": seconds, "reserved_gpus": 8,
                "reserved_gpu_seconds": seconds * 8, "model_api_calls_charged": 0, "host": "68.209.106.122",
                "independent_mapped_ids_reserved": sum(s["arm"] == "mapped" for s in self.samples.values()),
                "native_small_ids_reserved": sum(s["arm"] == "native-small" for s in self.samples.values()),
                "native_small_prior_evaluations": 94, "native_small_max_evaluations": 100,
                "infrastructure_deployment_attempts": len(self.results),
                "scope": "entire acquired online GPU lease including startup/failures; dollar rate belongs to task ledger"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    runner = Runner(args)
    try:
        runner.run()
    except Exception as exc:
        runner.status("blocked", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
