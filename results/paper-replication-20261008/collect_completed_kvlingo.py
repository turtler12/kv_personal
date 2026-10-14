#!/usr/bin/env python3
"""Collect and verify the retained original KV-Lingo campaign exactly once.

The remote side is read-only. This finite collector waits at most 18 hours for
the original queue and both GPU pipelines, downloads immutable evidence through
a unique local staging directory, verifies all three seeds and the aggregate,
then installs the seed-44 artifacts locally.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import tempfile
import time
import traceback
from typing import Any, Mapping


HOST = "ubuntu@68.209.74.213"
REMOTE_ROOT = Path("/home/ubuntu/kv-paper-replication-20261008")
LOCAL_ROOT = Path(__file__).resolve().parent
CASES = LOCAL_ROOT / "arc-challenge-v002.jsonl"
VERIFY_SCRIPT = LOCAL_ROOT / "verify_kvlingo_seed_artifacts.py"
DEADLINE_SECONDS = 18 * 60 * 60
POLL_SECONDS = 60
EXPECTED_ROWS = 1_172

QUEUE_STATE = REMOTE_ROOT / "queues/kvlingo-aggregate-v001.json"
QUEUE_SPEC = REMOTE_ROOT / "specs/kvlingo-aggregate-after-v001.json"
AGGREGATE = REMOTE_ROOT / "runs/kvlingo-three-seed-arc-v001.json"
SEED44_RUN = REMOTE_ROOT / "runs/kvlingo-paper-seed44-v002"
SEED44_CHECKPOINT = SEED44_RUN / "stage2-last.pt"
PIPELINES = {
    "gpu0": REMOTE_ROOT / "runs/kvlingo-paper-gpu0-v002/pipeline.json",
    "gpu1": REMOTE_ROOT / "runs/kvlingo-paper-gpu1-v002/pipeline.json",
}
JOBS = {
    "gpu0": REMOTE_ROOT / "jobs/kvlingo-paper-gpu0-v002",
    "gpu1": REMOTE_ROOT / "jobs/kvlingo-paper-gpu1-v002",
}
PIPELINE_SPEC_SHA256 = {
    "gpu0": "1d21d1cfdbfcb0e8212ded7ae13ce6f53afb5649dcefe80702df961ddffd7f5b",
    "gpu1": "7928ab4d0077984112c5c13ab4f97fdb64deb9226cc922bc6488f815e923a431",
}
QUEUE_SPEC_SHA256 = "4d4059e5f00bb4bab614095bd0fd1e714b69c5e4d61d2e6e05a9735290d31e5e"
EXPECTED_PHASES = {
    "gpu0": ["seed42-training", "seed42-arc", "seed44-training", "seed44-arc"],
    "gpu1": ["seed43-training", "seed43-arc"],
}
EXPECTED_QUEUE_COMMAND = [
    str(REMOTE_ROOT / "runtime/bin/python"), "-u",
    str(REMOTE_ROOT / "benchmark-v003/benchmark_arc.py"), "aggregate", "--reports",
    str(REMOTE_ROOT / "runs/kvlingo-paper-seed42-v002/arc-report.json"),
    str(REMOTE_ROOT / "runs/kvlingo-paper-seed43-v002/arc-report.json"),
    str(REMOTE_ROOT / "runs/kvlingo-paper-seed44-v002/arc-report.json"),
    "--output", str(AGGREGATE),
]
EXPECTED_PIPELINE_COMMANDS = {
    gpu: [
        str(REMOTE_ROOT / "runtime/bin/python"), "-u",
        str(REMOTE_ROOT / "benchmark-v003/run_pipeline.py"),
        "--spec", str(REMOTE_ROOT / f"specs/kvlingo-paper-{gpu}-v002.json"),
        "--output", str(REMOTE_ROOT / f"runs/kvlingo-paper-{gpu}-v002"),
    ]
    for gpu in ("gpu0", "gpu1")
}
CONNECTION_OPTIONS = [
    "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
]
SSH_BASE = ["ssh", *CONNECTION_OPTIONS]
SCP_BASE = ["scp", "-p", *CONNECTION_OPTIONS]


REMOTE_SNAPSHOT = r"""
import json, pathlib, sys
def read(path):
    path = pathlib.Path(path)
    return json.loads(path.read_text()) if path.is_file() else None
queue, p0, p1, j0, j1 = sys.argv[1:]
print(json.dumps({'queue': read(queue),
 'pipelines': {'gpu0': read(p0), 'gpu1': read(p1)},
 'jobs': {'gpu0': {'exit': read(str(pathlib.Path(j0)/'exit.json')),
                    'launch_error': read(str(pathlib.Path(j0)/'launch-error.json'))},
          'gpu1': {'exit': read(str(pathlib.Path(j1)/'exit.json')),
                    'launch_error': read(str(pathlib.Path(j1)/'launch-error.json'))}},
}, sort_keys=True))
"""

REMOTE_MANIFEST = r"""
import hashlib, json, pathlib, stat, sys
run, checkpoint, aggregate = map(pathlib.Path, sys.argv[1:4]); evidence = [pathlib.Path(p) for p in sys.argv[4:]]
def meta(path):
    mode = path.lstat().st_mode
    if not stat.S_ISREG(mode): raise RuntimeError('not a regular file: ' + str(path))
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b''): digest.update(chunk)
    return {'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}
if not run.is_dir(): raise RuntimeError('seed44 run missing')
run_files = {}
for path in sorted(run.rglob('*')):
    mode = path.lstat().st_mode; relative = path.relative_to(run).as_posix()
    if stat.S_ISLNK(mode): raise RuntimeError('symlink in seed44 run: ' + relative)
    if stat.S_ISDIR(mode): continue
    if not stat.S_ISREG(mode): raise RuntimeError('special file in seed44 run: ' + relative)
    if path.suffix in ('.json', '.jsonl'): run_files[relative] = meta(path)
required = {'arc-report.json', 'arc-predictions.jsonl', 'arc-predictions.jsonl.metadata.json',
            'evaluation.json', 'native-preflight.json'}
if not required.issubset(run_files): raise RuntimeError('seed44 completed run artifacts missing')
print(json.dumps({'run_files': run_files, 'checkpoint': meta(checkpoint),
                  'aggregate': meta(aggregate),
                  'evidence': {str(path): meta(path) for path in evidence}}, sort_keys=True))
"""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metadata(path: Path) -> dict[str, Any]:
    require(path.is_file() and not path.is_symlink(), f"not a regular local file: {path}")
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def terminal_state(snapshot: Mapping[str, Any]) -> str:
    queue = snapshot.get("queue")
    for gpu in ("gpu0", "gpu1"):
        job = snapshot.get("jobs", {}).get(gpu, {})
        if job.get("launch_error") is not None:
            raise RuntimeError(f"{gpu} wrapper admission/launch failed: {job['launch_error']}")
        exit_receipt = job.get("exit")
        if isinstance(exit_receipt, Mapping) and exit_receipt.get("exit_code") != 0:
            raise RuntimeError(f"{gpu} wrapper failed: {exit_receipt}")
        pipeline = snapshot.get("pipelines", {}).get(gpu)
        if isinstance(pipeline, Mapping):
            require(pipeline.get("spec_sha256") == PIPELINE_SPEC_SHA256[gpu],
                    f"{gpu} pipeline spec identity mismatch")
            for phase in pipeline.get("phases", []):
                if "exit_code" in phase and phase["exit_code"] != 0:
                    raise RuntimeError(f"{gpu} pipeline phase failed: {phase}")

    if isinstance(queue, Mapping):
        require(queue.get("spec_sha256") == QUEUE_SPEC_SHA256, "aggregate queue spec mismatch")
        require(queue.get("command") == EXPECTED_QUEUE_COMMAND, "aggregate queue command mismatch")
        if queue.get("phase") in {"failed", "timeout"}:
            raise RuntimeError(f"aggregate queue failed: {queue}")
        if queue.get("phase") == "complete" and queue.get("exit_code") != 0:
            raise RuntimeError(f"aggregate queue has invalid completion: {queue}")

    ready = isinstance(queue, Mapping) and queue.get("phase") == "complete" and queue.get("exit_code") == 0
    for gpu in ("gpu0", "gpu1"):
        pipeline = snapshot.get("pipelines", {}).get(gpu)
        job_exit = snapshot.get("jobs", {}).get(gpu, {}).get("exit")
        if not (isinstance(pipeline, Mapping) and pipeline.get("complete") is True
                and isinstance(job_exit, Mapping) and job_exit.get("exit_code") == 0):
            ready = False
            continue
        require([phase.get("name") for phase in pipeline.get("phases", [])] == EXPECTED_PHASES[gpu],
                f"{gpu} completed phase sequence mismatch")
        require(all(phase.get("exit_code") == 0 and not phase.get("missing_outputs")
                    for phase in pipeline["phases"]), f"{gpu} completion evidence invalid")
    return "ready" if ready else "waiting"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_copied_evidence(evidence: Path, snapshot: Mapping[str, Any]) -> None:
    require(sha256_file(evidence / "specs/kvlingo-aggregate-after-v001.json")
            == QUEUE_SPEC_SHA256, "copied aggregate spec identity mismatch")
    require(read_json(evidence / "queues/kvlingo-aggregate-v001.json")
            == snapshot.get("queue"), "copied queue receipt differs from terminal snapshot")
    for gpu in ("gpu0", "gpu1"):
        require(sha256_file(evidence / f"specs/kvlingo-paper-{gpu}-v002.json")
                == PIPELINE_SPEC_SHA256[gpu], f"copied {gpu} spec identity mismatch")
        require(read_json(evidence / f"runs/kvlingo-paper-{gpu}-v002/pipeline.json")
                == snapshot.get("pipelines", {}).get(gpu),
                f"copied {gpu} pipeline receipt differs from terminal snapshot")
        require(read_json(evidence / f"jobs/kvlingo-paper-{gpu}-v002/exit.json")
                == snapshot.get("jobs", {}).get(gpu, {}).get("exit"),
                f"copied {gpu} exit receipt differs from terminal snapshot")
        launched = read_json(evidence / f"jobs/kvlingo-paper-{gpu}-v002/launched.json")
        require(launched.get("command") == EXPECTED_PIPELINE_COMMANDS[gpu],
                f"copied {gpu} launched command differs from frozen pipeline")


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recompute_aggregate(run_dirs: Mapping[int, Path], benchmark: Any) -> dict[str, Any]:
    runs = []
    for seed in (42, 43, 44):
        report_path = run_dirs[seed] / "arc-report.json"
        predictions_path = run_dirs[seed] / "arc-predictions.jsonl"
        report = json.loads(report_path.read_text())
        rows = [json.loads(line) for line in predictions_path.read_text().splitlines() if line.strip()]
        require(len(rows) == EXPECTED_ROWS, f"seed {seed} prediction count mismatch")
        require(report.get("checkpoint_training_seed") == seed, f"seed {seed} report identity mismatch")
        runs.append({"seed": seed, "report": report, "report_path": report_path,
                     "predictions_path": predictions_path, "rows": rows})
    checkpoint_hashes = {run["report"]["identity"]["checkpoint"]["sha256"] for run in runs}
    require(len(checkpoint_hashes) == 3, "aggregate needs three distinct checkpoints")
    reference = runs[0]["report"]["identity"]
    protocol = dict(reference["protocol"])
    protocol.pop("evaluation_seed", None)
    expected_protocol = {
        "attention_backend": "sdpa", "decoding": "greedy", "limit": None,
        "max_new_tokens": 1024, "prompt_budget": 3072,
        "prompt_version": "arc-challenge-zero-shot-label-v1",
    }
    require(protocol == expected_protocol, "aggregate ARC protocol mismatch")
    for run in runs[1:]:
        identity = run["report"]["identity"]
        other_protocol = dict(identity["protocol"])
        other_protocol.pop("evaluation_seed", None)
        require(other_protocol == protocol and identity["models"] == reference["models"]
                and identity["data"] == reference["data"] and identity["code"] == reference["code"],
                "per-seed aggregate identities differ")

    row_maps = [{row["id"]: row for row in run["rows"]} for run in runs]
    case_ids = [row["id"] for row in runs[0]["rows"]]
    require(all(set(row_map) == set(case_ids) for row_map in row_maps),
            "aggregate case IDs differ across seeds")
    item_means = {arm: [] for arm in ("native", "mapped")}
    for case_id in case_ids:
        reference_case = (row_maps[0][case_id]["case_sha256"], row_maps[0][case_id]["answer_label"])
        require(all((row_map[case_id]["case_sha256"], row_map[case_id]["answer_label"])
                    == reference_case for row_map in row_maps), "aggregate case identity mismatch")
        for arm in item_means:
            item_means[arm].append(sum(int(row_map[case_id]["correct"][arm])
                                        for row_map in row_maps) / 3)

    scores = {}
    for arm in ("native", "mapped"):
        per_seed = {str(run["seed"]): sum(int(row["correct"][arm]) for row in run["rows"])
                    / EXPECTED_ROWS for run in runs}
        values = list(per_seed.values())
        scores[arm] = {
            "per_seed_accuracy": per_seed,
            "seed_mean_accuracy": statistics.mean(values),
            "seed_accuracy_sample_sd": statistics.stdev(values),
            "item_mean_accuracy": statistics.mean(item_means[arm]),
            "item_standard_error": statistics.stdev(item_means[arm]) / EXPECTED_ROWS ** 0.5,
        }
    differences = [mapped - native for mapped, native in zip(
        item_means["mapped"], item_means["native"], strict=True)]
    return {
        "scores": scores,
        "mapped_minus_native": {
            "item_mean": statistics.mean(differences),
            "item_standard_error": statistics.stdev(differences) / EXPECTED_ROWS ** 0.5,
            "paired_item_bootstrap_95_ci": benchmark.paired_bootstrap_ci(
                item_means["mapped"], item_means["native"], samples=10_000, seed=42),
        },
        "protocol": protocol,
        "checkpoint_sha256s": sorted(checkpoint_hashes),
    }


def compare_paired_summary(remote: Any, computed: Mapping[str, Any]) -> None:
    require(isinstance(remote, Mapping), "aggregate paired summary missing")
    se_key = "item_standard_error"
    require({key: value for key, value in remote.items() if key != se_key}
            == {key: value for key, value in computed.items() if key != se_key},
            "aggregate paired mean or bootstrap mismatch")
    expected, observed = computed[se_key], remote.get(se_key)
    # Python statistics.stdev changed its square-root implementation in 3.11.
    # The actual 3.10/3.11 results differ by one ULP; all other fields stay exact.
    require(isinstance(observed, (int, float)) and math.isfinite(observed)
            and observed in (expected, math.nextafter(expected, -math.inf),
                             math.nextafter(expected, math.inf)),
            "aggregate paired standard error differs by more than one ULP")


def compare_aggregate(remote: Mapping[str, Any], computed: Mapping[str, Any],
                      run_dirs: Mapping[int, Path]) -> None:
    require(remote.get("schema") == "kvlingo-arc-challenge-three-seed-aggregate.v1",
            "aggregate schema mismatch")
    require(remote.get("training_seeds") == [42, 43, 44] and remote.get("case_count") == EXPECTED_ROWS,
            "aggregate seed/count mismatch")
    require(remote.get("uncertainty_definition") == (
        "average correctness for each evaluation item across seeds 42/43/44, then "
        "sample standard deviation across item means divided by sqrt(number of items)"
    ), "aggregate uncertainty definition mismatch")
    require(remote.get("scores") == computed["scores"], "aggregate score summary mismatch")
    compare_paired_summary(remote.get("mapped_minus_native"), computed["mapped_minus_native"])
    require(remote.get("protocol") == computed["protocol"], "aggregate protocol mismatch")
    require(remote.get("paper_reference") == {
        "native_target_mean": 0.770, "native_target_item_standard_error": 0.012,
        "mapped_mean": 0.509, "mapped_item_standard_error": 0.012,
    }, "aggregate paper reference mismatch")
    remote_runs = remote.get("runs", [])
    require([run.get("training_seed") for run in remote_runs] == [42, 43, 44],
            "aggregate run ordering mismatch")
    for run in remote_runs:
        seed = run["training_seed"]
        for key, filename in (("report", "arc-report.json"),
                              ("predictions", "arc-predictions.jsonl")):
            observed = metadata(run_dirs[seed] / filename)
            expected_path = REMOTE_ROOT / f"runs/kvlingo-paper-seed{seed}-v002/{filename}"
            require(run[key].get("path") == str(expected_path),
                    f"aggregate seed {seed} {key} canonical path mismatch")
            require(run[key].get("bytes") == observed["bytes"]
                    and run[key].get("sha256") == observed["sha256"],
                    f"aggregate seed {seed} {key} hash mismatch")
        report = json.loads((run_dirs[seed] / "arc-report.json").read_text())
        expected_checkpoint = report["identity"]["checkpoint"]
        require(run["checkpoint"] == expected_checkpoint
                and run["checkpoint"].get("path") == str(
                    REMOTE_ROOT / f"runs/kvlingo-paper-seed{seed}-v002/stage2-last.pt"),
                f"aggregate seed {seed} checkpoint mismatch")


class Collector:
    def __init__(self) -> None:
        self.deadline = time.monotonic() + DEADLINE_SECONDS
        self.staging = Path(tempfile.mkdtemp(prefix=".kvlingo-completion-staging-", dir=LOCAL_ROOT))
        self.commands: list[dict[str, Any]] = []

    def remaining(self) -> float:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("18-hour collection deadline expired")
        return remaining

    def run(self, command: list[str], *, capture: bool = True) -> str:
        entry = {"argv": command, "started": time.time()}
        self.commands.append(entry)
        completed = subprocess.run(command, check=False, text=True,
                                   stdout=subprocess.PIPE if capture else None,
                                   stderr=subprocess.PIPE if capture else None,
                                   timeout=self.remaining())
        entry.update({"finished": time.time(), "returncode": completed.returncode})
        if completed.returncode:
            if capture:
                entry.update({"stdout": completed.stdout[-4000:], "stderr": completed.stderr[-4000:]})
            raise RuntimeError(f"command failed ({completed.returncode}): {command}")
        return completed.stdout if capture else ""

    def remote_json(self, code: str, *args: str) -> Any:
        remote = shlex.join(["python3", "-c", code, *args])
        return json.loads(self.run([*SSH_BASE, HOST, remote]))

    def scp(self, remote: Path, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        self.run([*SCP_BASE, f"{HOST}:{remote}", str(local)], capture=False)

    def wait(self) -> dict[str, Any]:
        while True:
            snapshot = self.remote_json(
                REMOTE_SNAPSHOT, str(QUEUE_STATE), str(PIPELINES["gpu0"]),
                str(PIPELINES["gpu1"]), str(JOBS["gpu0"]), str(JOBS["gpu1"]),
            )
            status = terminal_state(snapshot)
            atomic_json(self.staging / "poll-state.json",
                        {"status": status, "snapshot": snapshot, "updated": time.time()})
            if status == "ready":
                return snapshot
            time.sleep(min(POLL_SECONDS, self.remaining()))

    def collect(self) -> dict[str, Any]:
        final_paths = [
            LOCAL_ROOT / "kvlingo-paper-seed44-v002",
            LOCAL_ROOT / "checkpoints/kvlingo-seed44.pt",
            LOCAL_ROOT / "kvlingo-three-seed-arc-v001.json",
            LOCAL_ROOT / "kvlingo-completion-v001",
        ]
        require(not any(path.exists() or path.is_symlink() for path in final_paths),
                "a local completion destination already exists")
        snapshot = self.wait()
        evidence_paths = [
            QUEUE_STATE, QUEUE_SPEC, PIPELINES["gpu0"], PIPELINES["gpu1"],
            JOBS["gpu0"] / "exit.json", JOBS["gpu0"] / "launched.json",
            JOBS["gpu1"] / "exit.json", JOBS["gpu1"] / "launched.json",
            REMOTE_ROOT / "specs/kvlingo-paper-gpu0-v002.json",
            REMOTE_ROOT / "specs/kvlingo-paper-gpu1-v002.json",
        ]
        remote_manifest = self.remote_json(
            REMOTE_MANIFEST, str(SEED44_RUN), str(SEED44_CHECKPOINT), str(AGGREGATE),
            *(str(path) for path in evidence_paths),
        )
        staged_run = self.staging / "kvlingo-paper-seed44-v002"
        for relative in remote_manifest["run_files"]:
            self.scp(SEED44_RUN / relative, staged_run / relative)
        staged_checkpoint = self.staging / "kvlingo-seed44.pt"
        staged_aggregate = self.staging / "kvlingo-three-seed-arc-v001.json"
        self.scp(SEED44_CHECKPOINT, staged_checkpoint)
        self.scp(AGGREGATE, staged_aggregate)
        evidence = self.staging / "evidence"
        for path in evidence_paths:
            relative = path.relative_to(REMOTE_ROOT)
            self.scp(path, evidence / relative)

        for relative, expected in remote_manifest["run_files"].items():
            require(metadata(staged_run / relative) == expected,
                    f"seed44 run file hash mismatch: {relative}")
        require(metadata(staged_checkpoint) == remote_manifest["checkpoint"],
                "seed44 checkpoint transfer mismatch")
        require(metadata(staged_aggregate) == remote_manifest["aggregate"],
                "aggregate transfer mismatch")
        for path in evidence_paths:
            require(metadata(evidence / path.relative_to(REMOTE_ROOT))
                    == remote_manifest["evidence"][str(path)], f"evidence transfer mismatch: {path}")
        verify_copied_evidence(evidence, snapshot)
        require(self.remote_json(
            REMOTE_MANIFEST, str(SEED44_RUN), str(SEED44_CHECKPOINT), str(AGGREGATE),
            *(str(path) for path in evidence_paths),
        ) == remote_manifest, "remote artifacts changed during collection")

        verifier = load_module("verify_kvlingo_seed_artifacts_for_collection", VERIFY_SCRIPT)
        run_dirs = {
            42: LOCAL_ROOT / "kvlingo-paper-seed42-v002",
            43: LOCAL_ROOT / "kvlingo-paper-seed43-v002",
            44: staged_run,
        }
        checkpoints = {
            42: LOCAL_ROOT / "checkpoints/kvlingo-seed42.pt",
            43: LOCAL_ROOT / "checkpoints/kvlingo-seed43.pt",
            44: staged_checkpoint,
        }
        verifications = {}
        for seed in (42, 43, 44):
            args = argparse.Namespace(seed=seed, run_dir=run_dirs[seed],
                                      checkpoint=checkpoints[seed], cases=CASES)
            verifications[str(seed)] = verifier.verify(args)

        benchmark = verifier.load_benchmark()
        computed = recompute_aggregate(run_dirs, benchmark)
        remote_aggregate = json.loads(staged_aggregate.read_text())
        compare_aggregate(remote_aggregate, computed, run_dirs)
        require(not any(path.exists() or path.is_symlink() for path in final_paths),
                "a local completion destination appeared before install")
        os.rename(staged_run, final_paths[0])
        final_paths[1].parent.mkdir(parents=True, exist_ok=True)
        os.rename(staged_checkpoint, final_paths[1])
        os.rename(staged_aggregate, final_paths[2])
        final_seed44_args = argparse.Namespace(
            seed=44, run_dir=final_paths[0], checkpoint=final_paths[1], cases=CASES
        )
        verifications["44"] = verifier.verify(final_seed44_args)
        verifier.atomic_write(final_paths[0] / "local-verification.json", verifications["44"])
        completion = {
            "schema": "kvlingo-original-campaign-collection.v1", "complete": True,
            "source_host": "68.209.74.213", "remote_root": str(REMOTE_ROOT),
            "queue_spec_sha256": QUEUE_SPEC_SHA256, "terminal_snapshot": snapshot,
            "remote_manifest": remote_manifest, "seed_verifications": verifications,
            "independent_aggregate": computed, "aggregate_verified": True,
            "remote_side_read_only": True, "commands": self.commands,
            "finished": time.time(),
        }
        atomic_json(evidence / "receipt.json", completion)
        os.rename(evidence, final_paths[3])
        atomic_json(self.staging / "installed.json",
                    {"complete": True, "destinations": [str(path) for path in final_paths]})
        return completion


def main() -> int:
    collector = Collector()
    try:
        result = collector.collect()
    except BaseException as error:
        failure = {"schema": "kvlingo-original-campaign-collection-failure.v1",
                   "failed": True, "error_type": type(error).__name__, "error": str(error),
                   "traceback": traceback.format_exc(), "commands": collector.commands,
                   "time": time.time(), "staging": str(collector.staging)}
        atomic_json(collector.staging / "failure.json", failure)
        print(json.dumps(failure, indent=2, sort_keys=True))
        return 1
    print(json.dumps({"complete": True, "staging": str(collector.staging),
                      "aggregate": result["independent_aggregate"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
