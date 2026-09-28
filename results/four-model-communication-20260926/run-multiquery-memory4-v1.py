"""Launch memory4 only after frozen review, verification, and execution gates pass."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_exited(path: Path) -> None:
    old_pid = json.loads(path.read_text())["pid"]
    try:
        os.kill(old_pid, 0)
    except ProcessLookupError:
        return
    raise RuntimeError(f"Prior PID {old_pid} exists; inspect before launching")


def require_hashes(root: Path, expected: dict[str, str]) -> None:
    for relative, expected_hash in expected.items():
        path = root / relative
        if not path.is_file() or sha(path) != expected_hash:
            raise RuntimeError(f"Frozen file changed or is absent: {relative}")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--execution-probe", action="store_true")
args = parser.parse_args()
base = Path(__file__).resolve().parent
root = base.parents[1]
mode = "probe" if args.execution_probe else "train"
name = f"multiquery-memory4-{mode}-v1"
output = base / (
    "mps-qwen-phi-multiquery-memory4-probe-v1"
    if args.execution_probe
    else "mps-qwen-phi-train-multiquery-v1-memory4"
)
if output.exists():
    raise FileExistsError(output)

# Memory4 is a response to the preserved failed memory3 execution probe.
previous_launch = base / "multiquery-memory3-probe-v1-launch.json"
previous_exit = base / "multiquery-memory3-probe-v1-exit.json"
require_exited(previous_launch)
if json.loads(previous_exit.read_text())["exit_code"] != 1:
    raise RuntimeError("Expected preserved memory3 execution-probe OOM exit record")
if not (base / "mps-qwen-phi-multiquery-memory3-probe-v1/FAILED.json").is_file():
    raise RuntimeError("Preserved memory3 FAILED.json is absent")

amendment_path = base / "multiquery-memory4-amendment.json"
amendment = json.loads(amendment_path.read_text())
source_paths = {
    "frozen_adapter_sha256": root
    / "research/router/research/real_kv_transfer/mesh_adapter.py",
    "frozen_architectures_sha256": root
    / "research/router/research/real_kv_transfer/mesh_architectures.py",
    "frozen_campaign_sha256": root
    / "research/router/research/real_kv_transfer/mesh_campaign.py",
}
for key, path in source_paths.items():
    if sha(path) != amendment[key]:
        raise RuntimeError(
            f"{path.name} differs from independently reviewed memory4 source"
        )
if (
    sha(base / amendment["scientific_hypothesis"])
    != amendment["scientific_hypothesis_sha256"]
):
    raise RuntimeError("Scientific hypothesis changed")
for field in ("failure_report", "diagnosis", "design_review", "implementation_review"):
    if sha(base / amendment[field]) != amendment[f"{field}_sha256"]:
        raise RuntimeError(f"Memory4 evidence changed: {field}")

plan_path = base / "multiquery-memory4-probe-selection.json"
plan = json.loads(plan_path.read_text())
memory3_plan_path = base / "multiquery-memory3-probe-selection.json"
memory3_plan = json.loads(memory3_plan_path.read_text())
if (
    plan.get("schema") != "mesh-multiquery-memory4-probe-selection/v1"
    or plan.get("steps") != 212
    or plan.get("query_loss_items") != 1472
    or plan.get("selected_case_count") != 53
    or plan.get("complete_visits_per_case") != 4
    or plan.get("seed") != 20260926
    or plan.get("amendment_sha256") != sha(amendment_path)
    or plan.get("reused_memory3_selection_sha256") != sha(memory3_plan_path)
    or amendment.get("stress_probe_selection_source_sha256") != sha(memory3_plan_path)
):
    raise RuntimeError("Memory4 probe plan differs from the frozen reused schedule")
for key in (
    "steps",
    "query_loss_items",
    "expected_steps",
    "selected_case_ids",
    "selected_case_count",
    "complete_visits_per_case",
    "seed",
    "queries_per_prefix",
    "derived_capture_metadata_sha256",
    "exact_metrics",
):
    if plan.get(key) != memory3_plan.get(key):
        raise RuntimeError(f"Memory4 changed reused memory3 probe field: {key}")
if plan.get("campaign_sha256") != amendment["frozen_campaign_sha256"]:
    raise RuntimeError("Probe plan campaign binding differs from amendment")
if plan.get("adapter_sha256") != amendment["frozen_adapter_sha256"]:
    raise RuntimeError("Probe plan adapter binding differs from amendment")
if plan.get("architectures_sha256") != amendment["frozen_architectures_sha256"]:
    raise RuntimeError("Probe plan architecture binding differs from amendment")
probe_capture = base / "mps-capture-qwen3-train-multiquery-memory3-probe-v1"
require_hashes(probe_capture, plan["derived_capture_metadata_sha256"])

# This file is intentionally absent during scaffolding. Independent review owns it.
ready_path = base / "multiquery-memory4-prelaunch-verification.json"
if not ready_path.is_file():
    raise RuntimeError("Memory4 prelaunch verification is missing; launch is not ready")
ready = json.loads(ready_path.read_text())
if (
    ready.get("passed") is not True
    or ready.get("quality_certified") is not False
    or ready.get("amendment_sha256") != sha(amendment_path)
    or ready.get("selection_sha256") != sha(plan_path)
):
    raise RuntimeError(
        "Memory4 prelaunch verification has not passed the frozen contract"
    )
require_hashes(root, ready["frozen_files"])

operational_review_sha256 = None
if not args.execution_probe:
    probe_launch_path = base / "multiquery-memory4-probe-v1-launch.json"
    require_exited(probe_launch_path)
    if (
        json.loads((base / "multiquery-memory4-probe-v1-exit.json").read_text())[
            "exit_code"
        ]
        != 0
    ):
        raise RuntimeError("Memory4 execution probe failed")
    subprocess.run(
        [
            str(root / "research/kv-transfer/.venv/bin/python"),
            str(base / "verify-multiquery-memory4-probe-v1.py"),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    probe = json.loads((base / "multiquery-memory4-probe-v1-result.json").read_text())
    if (
        probe.get("execution_passed") is not True
        or probe.get("quality_certified") is not False
        or probe.get("checkpoint_promotion_allowed") is not False
        or probe.get("completed_steps") != plan["steps"]
        or probe.get("query_loss_items") != plan["query_loss_items"]
        or probe.get("receiver_backward_complete_events_verified")
        != plan["query_loss_items"]
    ):
        raise RuntimeError("Memory4 execution-probe verification failed")
    require_hashes(base, probe["file_sha256"])
    review_path = base / "multiquery-memory4-probe-v1-operational-review.json"
    review = json.loads(review_path.read_text())
    if (
        review.get("schema") != "mesh-multiquery-operational-review/v1"
        or review.get("quality_certified") is not False
        or review.get("operational_pressure_acceptable") is not True
    ):
        raise RuntimeError("Memory4 operational memory review has not passed")
    required_evidence = {
        "multiquery-memory4-probe-v1-result.json",
        "mps-qwen-phi-multiquery-memory4-probe-v1.log",
        "multiquery-memory4-probe-v1-memory-samples.jsonl",
        "multiquery-memory4-probe-v1-memory-summary.json",
    }
    if not required_evidence.issubset(review.get("file_sha256", {})):
        raise RuntimeError("Operational review lacks required bound evidence")
    if not review.get("rationale"):
        raise RuntimeError("Operational review lacks a reasoned pressure assessment")
    require_hashes(base, review["file_sha256"])
    operational_review_sha256 = sha(review_path)

# A broad read-only check guards against an unrecorded second model run.
processes = subprocess.check_output(["ps", "-Ao", "pid=,command="], text=True)
for line in processes.splitlines():
    if "python" in line.lower() and any(
        marker in line
        for marker in (
            "router.research.real_kv_transfer.mesh_campaign",
            "router.research.real_kv_transfer.cross_family_prefill",
            "length-sweep-v1/run.py",
            "functional-span-oracle/run.py",
            "output-span-oracle-diagnostic/run.py",
        )
    ):
        raise RuntimeError(f"Another model experiment may be active: {line}")

train_subset = "multiquery-memory3-probe-v1" if args.execution_probe else "scale-v1"
dev_subset = "memory-probe-v1" if args.execution_probe else "scale-v1"
for split, subset in (("train", train_subset), ("dev", dev_subset)):
    if not (base / f"mps-capture-qwen3-{split}-{subset}/DONE.json").exists():
        raise RuntimeError(f"Missing completed {split} capture")
steps, interval = (
    (plan["steps"], plan["steps"]) if args.execution_probe else (6144, 1536)
)
command = [
    str(root / "research/kv-transfer/.venv/bin/python"),
    "-u",
    "-m",
    "router.research.real_kv_transfer.mesh_campaign",
    "--manifest",
    str(base / "candidate-v3-frozen-local.json"),
    "--mode",
    "train",
    "--source",
    "qwen3",
    "--target",
    "phi3",
    "--device",
    "mps",
    "--dtype",
    "float16",
    "--attention",
    "eager",
    "--cases",
    str(base / f"mps-capture-qwen3-train-{train_subset}/cases.json"),
    "--source-capture",
    str(base / f"mps-capture-qwen3-train-{train_subset}"),
    "--dev-source-capture",
    str(base / f"mps-capture-qwen3-dev-{dev_subset}"),
    "--target-supervision",
    "online",
    "--switch-target-supervision",
    "--checkpoint",
    str(base / "mps-qwen-phi-train-v2/best.pt"),
    "--adapter-kind",
    "position",
    "--rank",
    "256",
    "--residual-rank",
    "64",
    "--queries-per-prefix",
    "8",
    "--steps",
    str(steps),
    "--eval-every",
    str(interval),
    "--max-new-tokens",
    "8",
    "--lr",
    "0.00003",
    "--kl-weight",
    "1.0",
    "--mse-weight",
    "0.02",
    "--mps-memory-fraction",
    "0.75",
    "--mps-empty-cache-every",
    "1",
    "--seed",
    "20260926",
    "--output",
    str(output),
]
with (base / f"{name}-launch.json").open("x") as record:
    with output.with_suffix(".log").open("x") as log:
        process = subprocess.Popen(
            command,
            cwd=root,
            env={**os.environ, "PYTHONPATH": str(root / "research")},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        assertion = subprocess.Popen(["caffeinate", "-is", "-w", str(process.pid)])
        launch = {
            "pid": process.pid,
            "power_assertion_pid": assertion.pid,
            "command": command,
            "started_unix": time.time(),
            "output": str(output),
            "quality_certified": False,
            "execution_probe": args.execution_probe,
            "hypothesis_sha256": amendment["scientific_hypothesis_sha256"],
            "prelaunch_sha256": sha(ready_path),
            "memory_amendment_sha256": sha(amendment_path),
            "probe_selection_sha256": sha(plan_path),
            "operational_review_sha256": operational_review_sha256,
            "launcher_sha256": sha(Path(__file__)),
        }
        json.dump(launch, record, indent=2)
        record.write("\n")
        record.flush()
        print(json.dumps(launch), flush=True)
        result = process.wait()
        assertion.wait()
(base / f"{name}-exit.json").write_text(
    json.dumps(
        {
            "exit_code": result,
            "finished_unix": time.time(),
            "quality_certified": False,
            "execution_probe": args.execution_probe,
        },
        indent=2,
    )
    + "\n"
)
raise SystemExit(result)
