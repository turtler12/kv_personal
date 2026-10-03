"""Bounded TRAIN-only memory-lifetime probe for the failed Phi-to-Granite retry."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import fcntl
import gc
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Mapping, Sequence

SCHEMA = "phi-granite-memory-lifetime-probe-protocol/v1"
RESULT_SCHEMA = "phi-granite-memory-lifetime-probe-result/v1"
REPORT_SCHEMA = "phi-granite-memory-lifetime-observations/v1"
ORIGINAL_PROTOCOL_SHA256 = "840359f813e8f111d8c2bd90ace0ff95020a281ff26cd26dbbff16babda27f72"
STEP0_SHA256 = "f27f7e3304eddab2ea98340f057785e08596c472c77ff305b4f188349a4786c7"
STEP0_BYTES = 616454265
UPDATES = 16
REPLAY_UPDATES = 15
REPLAY_FIELDS = (
    "ce",
    "kl_native_to_mapped",
    "normalized_prefix_cache_mse",
    "loss",
    "pre_clip_grad_norm",
)
TOLERANCE = 1e-5
PROCESS_CEILING_BYTES = 43 << 30
ABORT_MARGIN_BYTES = int(42.5 * (1 << 30))
SAMPLE_INTERVAL_SECONDS = 0.01
OUTPUT_ROOT = "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/retry-v2/memory-lifetime-probe-v1/attempt-v1/h100"


class ProbeError(RuntimeError):
    """The prospective probe contract or evidence failed."""


@contextmanager
def stage_timeout(seconds: int) -> Any:
    """Enforce the direct 600-second bound while preserving any prior handler."""
    if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0:
        raise ProbeError("stage timeout must be a positive integer")
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    if previous_timer[0] > 0:
        raise ProbeError("refusing to replace an active process timeout")

    def expired(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"memory probe exceeded {seconds} seconds")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def check(record: Mapping[str, Any]) -> Path:
    if set(record) != {"path", "bytes", "sha256"}:
        raise ProbeError("file binding fields changed")
    path = Path(str(record["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or isinstance(record["bytes"], bool)
        or not isinstance(record["bytes"], int)
        or path.stat().st_size != record["bytes"]
        or sha(path) != record["sha256"]
    ):
        raise ProbeError(f"bound file changed: {path}")
    return path


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def append(stream: Any, value: Any) -> None:
    stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _json(record: Mapping[str, Any]) -> Any:
    return json.loads(check(record).read_text())


def _validate_schedule(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    schedule = payload.get("training_order")
    training_ids = payload.get("training_ids")
    cases = payload.get("cases")
    if (
        not isinstance(schedule, list)
        or len(schedule) != 128
        or not isinstance(training_ids, list)
        or len(training_ids) != 128
        or not isinstance(cases, list)
    ):
        raise ProbeError("original TRAIN inventory changed")
    first = schedule[:UPDATES]
    ids: list[str] = []
    for step, row in enumerate(first, 1):
        if (
            not isinstance(row, dict)
            or set(row) != {"step", "block", "case_id"}
            or row.get("step") != step
            or row.get("block") != 1
            or not isinstance(row.get("case_id"), str)
        ):
            raise ProbeError("first-16 schedule changed")
        ids.append(row["case_id"])
    by_id = {case.get("id"): case for case in cases if isinstance(case, dict)}
    if len(set(ids)) != UPDATES or any(case_id not in training_ids for case_id in ids):
        raise ProbeError("probe schedule is not 16 unique TRAIN cases")
    if any(by_id.get(case_id, {}).get("study_split") != "training" for case_id in ids):
        raise ProbeError("DEV entered the memory probe")
    return first


def _validate_replay_rows(rows: Any, schedule: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(rows, list) or len(rows) != REPLAY_UPDATES:
        raise ProbeError("original replay evidence must contain exactly 15 rows")
    result: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        expected = schedule[index]
        if (
            not isinstance(row, dict)
            or row.get("step") != expected["step"]
            or row.get("block") != expected["block"]
            or row.get("case_id") != expected["case_id"]
        ):
            raise ProbeError("original replay identity/order changed")
        for field in REPLAY_FIELDS:
            value = row.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ProbeError(f"original replay field is nonfinite: {field}")
        result.append(row)
    return result


def compare_replay(measured: Mapping[str, Any], expected: Mapping[str, Any]) -> dict[str, Any]:
    deltas: dict[str, float] = {}
    for field in REPLAY_FIELDS:
        left, right = measured.get(field), expected.get(field)
        if (
            isinstance(left, bool)
            or not isinstance(left, (int, float))
            or isinstance(right, bool)
            or not isinstance(right, (int, float))
            or not math.isfinite(left)
            or not math.isfinite(right)
        ):
            raise ProbeError(f"measured replay field is nonfinite: {field}")
        delta = abs(float(left) - float(right))
        deltas[field] = delta
        if delta > TOLERANCE:
            raise ProbeError(f"numerical replay changed at {field}: {delta}")
    return {"passed": True, "tolerance": TOLERANCE, "absolute_deltas": deltas}


def observation_record(
    row: Mapping[str, Any], memory: Mapping[str, Any], replay: Mapping[str, Any] | None
) -> dict[str, Any]:
    return {
        "step": row["step"],
        "case_id": row["case_id"],
        "prefix_tokens": row["teacher_full_prefix_proof"]["prefix_tokens"],
        "measured_metrics": {field: row[field] for field in REPLAY_FIELDS},
        "before": memory["before"],
        "before_barrier": memory["before_barrier"],
        "after_barrier": memory["after_barrier"],
        "process_sampling": memory["process_sampling"],
        "after_process": memory["after_process"],
        "replay": replay,
    }


def _validate_protocol(path: Path, expected_sha256: str) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if sha(path) != expected_sha256:
        raise ProbeError("probe protocol changed")
    protocol = json.loads(path.read_text())
    required = {
        "schema", "seed", "updates", "replay_updates", "sample_interval_seconds",
        "abort_margin_bytes", "timeout_seconds", "cuda", "lock", "runtime_versions", "output_root",
        "code", "original_protocol", "original_driver", "data", "manifest",
        "captures", "step0", "initialization_report", "solver_validation",
        "adapter_manifest", "original_updates", "training_authorized",
        "quality_certified", "promotion_allowed",
    }
    if (
        not isinstance(protocol, dict)
        or set(protocol) != required
        or protocol.get("schema") != SCHEMA
        or protocol.get("seed") != 2026100103
        or protocol.get("updates") != UPDATES
        or protocol.get("replay_updates") != REPLAY_UPDATES
        or protocol.get("sample_interval_seconds") != SAMPLE_INTERVAL_SECONDS
        or protocol.get("abort_margin_bytes") != ABORT_MARGIN_BYTES
        or protocol.get("timeout_seconds") != 600
        or protocol.get("training_authorized") is not True
        or protocol.get("quality_certified") is not False
        or protocol.get("promotion_allowed") is not False
        or protocol.get("output_root") != OUTPUT_ROOT
        or set(protocol.get("code", {})) != {"probe"}
    ):
        raise ProbeError("probe contract changed")
    cuda = protocol.get("cuda")
    if (
        not isinstance(cuda, dict)
        or cuda.get("device") != "cuda:0"
        or cuda.get("gpu_uuid") != "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e"
        or cuda.get("protected_pid") != 68068
        or cuda.get("process_ceiling_bytes") != PROCESS_CEILING_BYTES
        or cuda.get("allocator_limit_bytes") != 44 << 30
    ):
        raise ProbeError("CUDA limits changed")
    lock = protocol.get("lock")
    if (
        not isinstance(lock, dict)
        or set(lock) != {"path", "device", "inode"}
        or not isinstance(lock.get("device"), int)
        or isinstance(lock.get("device"), bool)
        or not isinstance(lock.get("inode"), int)
        or isinstance(lock.get("inode"), bool)
    ):
        raise ProbeError("persistent lock contract changed")
    for record in (
        protocol["code"]["probe"], protocol["original_protocol"], protocol["original_driver"],
        protocol["data"], protocol["manifest"], protocol["captures"], protocol["step0"],
        protocol["initialization_report"], protocol["solver_validation"],
        protocol["adapter_manifest"], protocol["original_updates"],
    ):
        check(record)
    if check(protocol["code"]["probe"]).resolve() != Path(__file__).resolve():
        raise ProbeError("probe code binding differs from executing file")
    if protocol["original_protocol"]["sha256"] != ORIGINAL_PROTOCOL_SHA256:
        raise ProbeError("original frozen protocol binding changed")
    if protocol["step0"]["sha256"] != STEP0_SHA256 or protocol["step0"]["bytes"] != STEP0_BYTES:
        raise ProbeError("original step-0 checkpoint binding changed")
    original_protocol = _json(protocol["original_protocol"])
    if (
        not isinstance(original_protocol, dict)
        or protocol["original_driver"] != original_protocol.get("code", {}).get("driver")
        or protocol["data"] != original_protocol.get("data")
        or protocol["manifest"] != original_protocol.get("manifest")
        or protocol["cuda"] != original_protocol.get("cuda")
        or protocol["lock"] != original_protocol.get("lock")
        or protocol["runtime_versions"] != original_protocol.get("runtime_versions")
    ):
        raise ProbeError("probe does not exactly inherit the frozen retry closure")
    payload = _json(protocol["data"])
    schedule = _validate_schedule(payload)
    rows = _validate_replay_rows(
        [json.loads(line) for line in check(protocol["original_updates"]).read_text().splitlines()],
        schedule,
    )
    return protocol, payload, schedule, rows


def _load_bound(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ProbeError(f"cannot import bound module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _torch_snapshot(torch: Any) -> dict[str, int]:
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def lifetime_barrier(torch: Any) -> dict[str, int]:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return _torch_snapshot(torch)


def cleanup_preserving_primary(
    primary: BaseException | None,
    cleanup: Any,
    cleanup_error_sink: Any,
) -> Any:
    """Release traceback-held graphs before cleanup without masking the primary."""
    primary_traceback = primary.__traceback__ if primary is not None else None
    if primary_traceback is not None:
        traceback.clear_frames(primary_traceback)
    cleanup_result = None
    cleanup_error: BaseException | None = None
    try:
        cleanup_result = cleanup()
    except BaseException as error:
        cleanup_error = error
        cleanup_error_sink(
            {
                "error": str(error),
                "type": type(error).__name__,
                "traceback": traceback.format_exc(),
            }
        )
        traceback.clear_frames(error.__traceback__)
    if primary is not None:
        raise primary.with_traceback(primary_traceback)
    if cleanup_error is not None:
        raise cleanup_error
    return cleanup_result


def _sample_process(protocol: Mapping[str, Any]) -> dict[str, Any]:
    cuda = protocol["cuda"]
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    own = 0
    processes: list[dict[str, int]] = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if not row or row[0] != cuda["gpu_uuid"]:
            continue
        pid, used = int(row[1]), int(row[2]) << 20
        if pid not in {cuda["protected_pid"], os.getpid()}:
            raise ProbeError(f"unexpected GPU process: {pid}")
        processes.append({"pid": pid, "used_bytes": used})
        if pid == os.getpid():
            own = used
    return {"own_bytes": own, "processes": processes, "unix": time.time()}


class ProcessSampler:
    def __init__(self, protocol: Mapping[str, Any]) -> None:
        self.protocol = protocol
        self.samples: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.stop.is_set():
            try:
                self.samples.append(_sample_process(self.protocol))
            except BaseException as error:
                self.errors.append(f"{type(error).__name__}: {error}")
            self.stop.wait(SAMPLE_INTERVAL_SECONDS)

    def __enter__(self) -> "ProcessSampler":
        self.thread.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.stop.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise ProbeError("process sampler did not stop")

    def result(self) -> dict[str, Any]:
        maximum = max((row["own_bytes"] for row in self.samples), default=0)
        return {
            "samples": self.samples,
            "sample_count": len(self.samples),
            "maximum_own_bytes": maximum,
            "hard_ceiling_exceeded": maximum > PROCESS_CEILING_BYTES,
            "abort_margin_exceeded": maximum > ABORT_MARGIN_BYTES,
            "sampling_errors": self.errors,
        }


def _load_source(
    record: Mapping[str, Any], torch: Any, *, case_id: str, article_sha256: str
) -> dict[str, Any]:
    path = check(record)
    value = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(value, dict) or set(value) != {
        "source", "case_id", "article_sha256", "source_geometry", "prefix_ids", "prefix_sha256"
    }:
        raise ProbeError("source capture payload changed")
    if value["case_id"] != case_id or value["article_sha256"] != article_sha256:
        raise ProbeError("source capture identity changed")
    return value


def execute_step(
    *, protocol: Mapping[str, Any], record: Mapping[str, Any], case: Mapping[str, Any],
    capture: Mapping[str, Any], runtime: Any, rendering: Any, train_core: Any,
    adapter: Any, optimizer: Any, torch: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one update in a disposable frame so exception-held graphs can be cleared."""
    source_saved = rendered = source = plan = measured = None
    torch.cuda.reset_peak_memory_stats()
    before = {"torch": _torch_snapshot(torch), "process": _sample_process(protocol)}
    with ProcessSampler(protocol) as sampler:
        try:
            source_saved = _load_source(
                capture["file"], torch, case_id=str(record["case_id"]),
                article_sha256=str(case["article_sha256"]),
            )
            base = importlib.import_module("base_driver")
            rendered = base.checked_render(runtime, case, rendering)
            source = source_saved["source"].to("cuda:0").detach()
            plan = rendering.alignment_plan(
                source_saved["source_geometry"], rendered["geometry"], device="cuda:0"
            )
            measured = train_core.train_step(
                runtime, adapter, source, plan, rendered, optimizer, torch
            )
            row = {
                "step": record["step"], "block": record["block"],
                "case_id": record["case_id"], **measured,
            }
        finally:
            source = plan = rendered = source_saved = measured = None
            before_barrier = _torch_snapshot(torch)
            after_barrier = lifetime_barrier(torch)
    return row, {
        "before": before,
        "before_barrier": before_barrier,
        "after_barrier": after_barrier,
        "process_sampling": sampler.result(),
        "after_process": _sample_process(protocol),
    }


def execute(protocol: dict[str, Any], payload: dict[str, Any], schedule: Sequence[Mapping[str, Any]], replay_rows: Sequence[Mapping[str, Any]], output: Path) -> dict[str, Any]:
    started = time.monotonic()
    original_code = check(protocol["original_driver"]).parent
    sys.path.insert(0, str(original_code))
    original_driver = _load_bound("frozen_retry_v2_driver", check(protocol["original_driver"]))
    frozen_protocol, frozen_payload = original_driver.validate(
        check(protocol["original_protocol"]), ORIGINAL_PROTOCOL_SHA256
    )
    if frozen_payload != payload or frozen_protocol["data"] != protocol["data"]:
        raise ProbeError("probe data differs from frozen retry")

    os.environ.update({
        "CUDA_VISIBLE_DEVICES": protocol["cuda"]["gpu_uuid"],
        "USE_TF": "0", "USE_FLAX": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
    })
    guard = importlib.import_module("resource_guard")
    setattr(guard, "ROOT", Path(protocol["output_root"]))
    admission = guard.resources(protocol, admission=True)
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    import mesh_rendering as rendering
    import roster_runtime as roster
    import train_core

    if {key: importlib.metadata.version(key) for key in protocol["runtime_versions"]} != protocol["runtime_versions"]:
        raise ProbeError("runtime versions changed")
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(protocol["cuda"]["allocator_limit_bytes"] / total, 0)
    torch.manual_seed(protocol["seed"])
    write(output / "RUN.json", {"pid": os.getpid(), "unix": time.time(), "protocol_sha256": sha(Path(protocol["protocol_path"])), "admission": admission})

    manifest = _json(protocol["manifest"])
    captures = _json(protocol["captures"])
    initialization = _json(protocol["initialization_report"])
    solver_validation = _json(protocol["solver_validation"])
    if set(captures) != {case["id"] for case in payload["cases"]}:
        raise ProbeError("source capture inventory changed")
    runtime = adapter = optimizer = None
    result: dict[str, Any] | None = None
    primary: BaseException | None = None
    try:
        runtime = roster.NativeRuntime(
            torch, transformers, rendering, manifest, "granite", "cuda:0"
        )
        before_model = roster.parameter_manifest(torch, runtime.model)
        adapter = original_driver.load_endpoint(
            protocol["step0"], 0, frozen_protocol, manifest, initialization,
            solver_validation, torch,
        ).train().requires_grad_(True)
        if roster.parameter_manifest(torch, adapter) != _json(protocol["adapter_manifest"]):
            raise ProbeError("loaded step-0 adapter manifest changed")
        optimizer = train_core.build_optimizer(adapter, torch)
        by_id = {case["id"]: case for case in payload["cases"]}
        observations_path = output / "observations.jsonl"
        replay_out: list[dict[str, Any]] = []
        completed = 0
        with observations_path.open("x") as stream:
            for index, record in enumerate(schedule):
                if time.monotonic() - started > protocol["timeout_seconds"]:
                    raise TimeoutError("memory probe exceeded its 600-second budget")
                case_id = record["case_id"]
                case = by_id[case_id]
                capture = captures[case_id]
                if case["study_split"] != "training":
                    raise ProbeError("DEV entered execution")
                row, memory = execute_step(
                    protocol=protocol, record=record, case=case, capture=capture,
                    runtime=runtime, rendering=rendering, train_core=train_core,
                    adapter=adapter, optimizer=optimizer, torch=torch,
                )
                process = memory["process_sampling"]
                after_process = memory["after_process"]
                measured_metrics = {field: row[field] for field in REPLAY_FIELDS}
                replay = None
                if index < REPLAY_UPDATES:
                    replay = compare_replay(measured_metrics, replay_rows[index])
                    replay_out.append({"step": row["step"], "case_id": case_id, **replay})
                append(stream, observation_record(row, memory, replay))
                if process["sampling_errors"]:
                    raise ProbeError("process sampling failed")
                if process["hard_ceiling_exceeded"] or after_process["own_bytes"] > PROCESS_CEILING_BYTES:
                    raise ProbeError("43 GiB hard process ceiling exceeded")
                if process["abort_margin_exceeded"] or after_process["own_bytes"] > ABORT_MARGIN_BYTES:
                    raise ProbeError("42.5 GiB prospective abort margin exceeded")
                completed += 1
                del row
        if time.monotonic() - started > protocol["timeout_seconds"]:
            raise TimeoutError("memory probe exceeded its 600-second budget")
        optimizer.zero_grad(set_to_none=True)
        after_model = roster.parameter_manifest(torch, runtime.model)
        if before_model != after_model:
            raise ProbeError("frozen Granite model changed")
        for case_id in [row["case_id"] for row in schedule]:
            check(captures[case_id]["file"])
        for record in (
            protocol["code"]["probe"], protocol["original_protocol"],
            protocol["original_driver"], protocol["data"], protocol["manifest"],
            protocol["captures"], protocol["step0"], protocol["initialization_report"],
            protocol["solver_validation"], protocol["adapter_manifest"],
            protocol["original_updates"],
        ):
            check(record)
        write(output / "replay.json", {"rows": replay_out, "all_first_15_within_1e-5": len(replay_out) == REPLAY_UPDATES})
        result = {
            "schema": RESULT_SCHEMA, "updates": completed, "replay_updates": len(replay_out),
            "all_first_15_within_1e-5": len(replay_out) == REPLAY_UPDATES,
            "lifecycle_barrier": ["gc.collect", "cuda.synchronize", "cuda.empty_cache", "cuda.synchronize"],
            "weights_discarded": True, "dev_accessed": False, "training_performed": True,
            "allocator_fragmentation_proven": False, "quality_certified": False, "promotion_allowed": False,
            "observations_schema": REPORT_SCHEMA,
            "observations": binding(observations_path), "replay": binding(output / "replay.json"),
            "starting_checkpoint": dict(protocol["step0"]),
            "model_manifest_sha256": before_model["manifest_sha256"],
        }
    except BaseException as error:
        primary = error
        write(
            output / "primary-error.json",
            {
                "error": str(error),
                "type": type(error).__name__,
                "traceback": traceback.format_exc(),
            },
        )

    def cleanup_action() -> dict[str, Any]:
        nonlocal optimizer, adapter, runtime
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        optimizer = None
        adapter = None
        cleanup = roster._final_cleanup(torch, runtime)
        runtime = None
        if (output / "cleanup.json").exists():
            raise ProbeError("cleanup evidence already exists")
        write(output / "cleanup.json", cleanup)
        if not cleanup["strict_zero"]:
            raise ProbeError("probe cleanup was not strict zero")
        return cleanup

    def cleanup_error_sink(value: Any) -> None:
        path = output / "cleanup-error.json"
        if not path.exists():
            write(path, value)

    cleanup_preserving_primary(primary, cleanup_action, cleanup_error_sink)
    if result is None:
        raise ProbeError("probe completed without a result")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol, payload, schedule, replay_rows = _validate_protocol(args.protocol, args.protocol_sha256)
    protocol["protocol_path"] = str(args.protocol)
    if args.validate_only:
        print(json.dumps({"validated": True, "gpu_started": False, "protocol_sha256": args.protocol_sha256}))
        return
    lock = Path(protocol["lock"]["path"]).open("r+")
    stat = os.fstat(lock.fileno())
    if (stat.st_dev, stat.st_ino) != (protocol["lock"]["device"], protocol["lock"]["inode"]):
        raise ProbeError("persistent lock replaced")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = Path(protocol["output_root"]) / "run-v1"
    created = False
    try:
        output.mkdir(exist_ok=False)
        created = True
        write(output / "timeout-contract.json", {
            "seconds": protocol["timeout_seconds"], "mechanism": "SIGALRM/ITIMER_REAL",
            "outer_monitor_required": True,
        })
        with stage_timeout(protocol["timeout_seconds"]):
            result = execute(protocol, payload, schedule, replay_rows, output)
        result["cleanup"] = binding(output / "cleanup.json")
        write(output / "result.json", result)
        write(output / "WORK-COMPLETE.json", {
            "result_sha256": sha(output / "result.json"), "protocol_sha256": args.protocol_sha256,
            "updates": UPDATES, "strict_zero": json.loads((output / "cleanup.json").read_text())["strict_zero"],
            "quality_certified": False, "promotion_allowed": False,
        })
    except BaseException as error:
        if created and not (output / "FAILED.json").exists():
            write(output / "FAILED.json", {"error": str(error), "type": type(error).__name__, "traceback": traceback.format_exc(), "quality_certified": False})
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    main()
