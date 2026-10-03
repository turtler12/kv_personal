"""Fresh Phi-to-Granite natural-continuation training pilot."""

from __future__ import annotations

import argparse
import fcntl
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import threading
import time
import traceback
from typing import Any

SCHEMA = "phi-granite-natural-pilot-protocol/v1"
RESULT_SCHEMA = "phi-granite-natural-pilot-result/v1"
CHECKPOINT_SCHEMA = "phi-granite-natural-adapter/v1"
CODE_FILES = {
    "driver": "pilot_driver.py",
    "launch": "transfer_launch.py",
    "base_driver": "base_driver.py",
    "runtime": "transfer_runtime.py",
    "scoring": "continuation_scoring.py",
    "controls": "transfer_controls.py",
    "prepare": "prepare_data.py",
    "training": "train_core.py",
    "initializer": "fresh_adapter_init.py",
    "roster_runtime": "roster_runtime.py",
    "resource_guard": "resource_guard.py",
    "mesh_adapter": "mesh_adapter.py",
    "mesh_architectures": "mesh_architectures.py",
    "mesh_rendering": "mesh_rendering.py",
}
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 6144,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
ARMS = [
    "native_cached",
    "mapped_correct_source",
    "physical_source_zero",
    "shuffled_source",
    "frozen_untrained_mapper",
]


def sha(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(record: dict[str, Any]) -> Path:
    path = Path(record["path"])
    if (
        set(record) != {"path", "bytes", "sha256"}
        or not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != record["bytes"]
        or sha(path) != record["sha256"]
    ):
        raise ValueError(f"file binding changed: {path}")
    return path


def validate(path: Path, expected: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if sha(path) != expected:
        raise ValueError("protocol changed")
    p = json.loads(path.read_text())
    expected_gates = {
        "minimum_mean_nll_gap_improvement": 0.1,
        "minimum_mean_teacher_kl_improvement": 0.1,
        "minimum_joint_improved_cases": 10,
        "source_control_mean_nll_and_kl_strict_advantage": True,
        "minimum_cases_beating_all_controls": 10,
    }
    if (
        p.get("schema") != SCHEMA
        or p.get("worker_id") != "h100"
        or p.get("source_alias") != "phi3"
        or p.get("target_alias") != "granite"
        or p.get("seed") != 2026100103
        or p.get("updates") != 128
        or p.get("train_cases") != 128
        or p.get("validation_cases") != 32
        or p.get("case_count") != 160
        or p.get("scored_tokens") != 64
        or p.get("timeout_seconds") != 3600
        or p.get("stage_timeout_seconds")
        != {"source": 900, "initialization_scratch": 1200, "recipient": 1200}
        or p.get("checkpoint_load_dtype") != "float16"
        or p.get("source_execution_dtype") != "float16"
        or p.get("target_execution_dtype") != "float32"
        or p.get("attention") != "eager"
        or p.get("optimizer")
        != {
            "name": "AdamW",
            "lr": 1e-5,
            "eps": 1e-6,
            "weight_decay": 0.01,
            "foreach": False,
            "clip_norm": 1.0,
        }
        or p.get("objective")
        != {"ce": 1.0, "kl_native_to_mapped": 1.0, "normalized_prefix_cache_mse": 0.02}
        or p.get("dimensions") != DIMENSIONS
        or p.get("initialization")
        != {"cases": 16, "seed": 2026100103, "ridge": 0.01, "maximum_tokens": 16384}
        or p.get("memory_preflight")
        != {
            "scratch_updates": 1,
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
            "rebuild_after": True,
        }
        or p.get("checkpoint_steps") != [0, 128]
        or p.get("sole_evaluation_step") != 128
        or p.get("comparison_baselines") != ["initializer"]
        or p.get("arms") != ARMS
        or p.get("parity")
        != {"exact_argmax": True, "nll_tolerance": 1e-4, "kl_tolerance": 1e-5}
        or p.get("validation_gates_per_bucket") != expected_gates
        or p.get("absolute_diagnostic_gates_per_bucket")
        != {"maximum_nll_gap": 0.02, "maximum_teacher_kl": 0.02}
        or p.get("training_authorized") is not True
        or p.get("quality_certified") is not False
        or p.get("promotion_allowed") is not False
        or set(p.get("code", {})) != set(CODE_FILES)
        or p.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/attempt-v1/h100"
    ):
        raise ValueError("prospective pilot contract changed")
    lock = p.get("lock", {})
    if (
        set(lock) != {"path", "device", "inode"}
        or lock["path"]
        != "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock"
        or isinstance(lock["device"], bool)
        or not isinstance(lock["device"], int)
        or isinstance(lock["inode"], bool)
        or not isinstance(lock["inode"], int)
    ):
        raise ValueError("persistent lock contract changed")
    for key, name in CODE_FILES.items():
        if check(p["code"][key]).resolve() != Path(__file__).resolve().parent / name:
            raise ValueError("dependency differs from bound sibling")
    for record in (p["manifest"], p["data"], p["plan"]):
        check(record)
    import prepare_data
    import resource_guard as guard

    if (
        p["cuda"]
        != {
            "device": "cuda:0",
            "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
            "protected_pid": 68068,
            **guard.LIMITS,
        }
        or p["runtime_versions"] != guard.VERSIONS
        or {key: importlib.metadata.version(key) for key in guard.VERSIONS}
        != guard.VERSIONS
    ):
        raise ValueError("CUDA or package contract changed")
    payload = json.loads(check(p["data"]).read_text())
    prepare_data.validate_payload(payload)
    return p, payload


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _lineage(
    protocol: dict[str, Any], manifest: dict[str, Any], initialization: dict[str, Any]
) -> dict[str, Any]:
    return {
        "source_identity": manifest["models"]["phi3"]["identity"],
        "target_identity": manifest["models"]["granite"]["identity"],
        "training_data_sha256": protocol["data"]["sha256"],
        "initialization_proof_sha256": _initialization_sha(initialization),
        "seed": 2026100103,
        "ridge": 0.01,
        "maximum_tokens": 16384,
    }


def _initialization_sha(report: dict[str, Any]) -> str:
    import fresh_adapter_init as fresh

    return fresh._canonical(report)


def save_checkpoint(
    adapter: Any,
    step: int,
    protocol: dict[str, Any],
    manifest: dict[str, Any],
    initialization: dict[str, Any],
    output: Path,
    torch: Any,
) -> dict[str, Any]:
    import resource_guard as guard
    from mesh_rendering import POSITION_FEATURE_SCHEMA, POSITION_FEATURE_WIDTH

    saved = {
        "schema": CHECKPOINT_SCHEMA,
        "step": step,
        "pilot_update": step,
        "dimensions": dict(adapter.dimensions),
        "state_dict": {
            name: value.detach().cpu().clone()
            for name, value in adapter.state_dict().items()
        },
        "position_feature_schema": POSITION_FEATURE_SCHEMA,
        "position_feature_width": POSITION_FEATURE_WIDTH,
        "lineage": _lineage(protocol, manifest, initialization),
        "target_supervision": "online",
        "quality_certified": False,
        "promotion_allowed": False,
    }
    path = output / f"step-{step:05d}.pt"
    with path.open("xb") as stream:
        torch.save(saved, stream)
        stream.flush()
        os.fsync(stream.fileno())
    record = guard.binding(path)
    write(output / f"step-{step:05d}.json", record)
    return record


def load_endpoint(
    record: dict[str, Any],
    expected_step: int,
    protocol: dict[str, Any],
    manifest: dict[str, Any],
    initialization: dict[str, Any],
    torch: Any,
) -> Any:
    from mesh_adapter import PositionAwareAdapter
    from mesh_rendering import POSITION_FEATURE_SCHEMA, POSITION_FEATURE_WIDTH

    saved = torch.load(check(record), weights_only=True, map_location="cpu")
    if (
        saved.get("schema") != CHECKPOINT_SCHEMA
        or saved.get("step") != expected_step
        or saved.get("pilot_update") != expected_step
        or saved.get("dimensions") != DIMENSIONS
        or saved.get("lineage") != _lineage(protocol, manifest, initialization)
        or saved.get("position_feature_schema") != POSITION_FEATURE_SCHEMA
        or saved.get("position_feature_width") != POSITION_FEATURE_WIDTH
        or saved.get("quality_certified") is not False
        or saved.get("promotion_allowed") is not False
    ):
        raise ValueError("fresh endpoint lineage/schema changed")
    adapter = PositionAwareAdapter(**DIMENSIONS).to("cuda:0")
    adapter.load_state_dict(saved["state_dict"], strict=True)
    return adapter.eval().requires_grad_(False)


def _initialization_pairs(
    runtime: Any,
    payload: dict[str, Any],
    captures: dict[str, Any],
    torch: Any,
    monitor: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import fresh_adapter_init as fresh
    import continuation_scoring as scoring
    import mesh_architectures as architectures
    import mesh_rendering as rendering
    import roster_runtime as roster
    import transfer_runtime as runtime_api
    import base_driver as base

    by_id = {case["id"]: case for case in payload["cases"]}
    pairs: list[dict[str, Any]] = []
    declarations: list[dict[str, Any]] = []
    for index, case_id in enumerate(payload["initialization_ids"]):
        case = by_id[case_id]
        captured = captures[case_id]
        source_saved = torch.load(
            check(captured["file"]), weights_only=True, map_location="cpu"
        )
        expected_source = case["render_checks"]["phi3"]["prefix_ids"]
        if (
            source_saved["case_id"] != case_id
            or source_saved["article_sha256"] != case["article_sha256"]
            or len(source_saved["prefix_ids"]) != expected_source["count"]
            or base.rendering_sha(source_saved["prefix_ids"])
            != expected_source["sha256"]
        ):
            raise ValueError("initialization source identity changed")
        rendered = base.checked_render(runtime, case, rendering)
        cache = runtime_api.prefix_cache(
            runtime, rendered, purpose="initialization_native_prefix"
        )
        scoring.validate_prefill(
            runtime.trace,
            rendered["prefix_ids"],
            model_id="granite",
            purpose="initialization_native_prefix",
        )
        target = (
            architectures.cache_to_content(cache, runtime.model)[
                :, : len(rendered["prefix_ids"]), :
            ]
            .detach()
            .float()
            .cpu()
        )
        proof = {
            "input_tokens": len(rendered["prefix_ids"]),
            "consumed_input_ids": rendered["prefix_ids"],
            "input_ids_sha256": roster.canonical_sha256([rendered["prefix_ids"]]),
            "resulting_cache_tokens": len(rendered["prefix_ids"]),
        }
        source = source_saved["source"].detach().float().cpu()
        source_digest = fresh._tensor_digest(source)
        declaration = {
            "case_id": case_id,
            "article_sha256": case["article_sha256"],
            "source_capture_sha256": captured["file"]["sha256"],
            "source_tensor_sha256": source_digest,
            "source_render_sha256": fresh._canonical(
                {
                    "prefix_ids": source_saved["prefix_ids"],
                    "geometry": source_saved["source_geometry"],
                }
            ),
            "target_render_sha256": fresh._canonical(
                {"prefix_ids": rendered["prefix_ids"], "geometry": rendered["geometry"]}
            ),
        }
        declarations.append(declaration)
        pairs.append(
            {
                **declaration,
                "study_split": case["study_split"],
                "source": source,
                "target": target,
                "source_geometry": source_saved["source_geometry"],
                "target_geometry": rendered["geometry"],
                "source_prefix_ids": source_saved["prefix_ids"],
                "target_prefix_ids": rendered["prefix_ids"],
                "target_native_prefix_proof": proof,
            }
        )
        del cache, source_saved
        monitor(
            {"stage": "initialization_teacher", "completed": index + 1, "total": 16}
        )
    return pairs, declarations


def _initialize(
    pairs: Any, declarations: Any, payload: Any, torch: Any
) -> tuple[Any, dict[str, Any]]:
    import fresh_adapter_init as fresh
    import mesh_rendering as rendering
    from mesh_adapter import PositionAwareAdapter

    return fresh.init_from_paired_captures(
        pairs,
        predeclared=declarations,
        training_case_ids=payload["training_ids"],
        adapter_class=PositionAwareAdapter,
        rendering=rendering,
        torch=torch,
        seed=2026100103,
    )


def _scratch(
    runtime: Any,
    adapter: Any,
    protocol: Any,
    payload: Any,
    captures: Any,
    torch: Any,
    guard: Any,
    monitor: Any,
) -> dict[str, Any]:
    import base_driver as base
    import mesh_rendering as rendering
    import train_core

    case = next(
        row for row in payload["cases"] if row["id"] == payload["scratch_train_id"]
    )
    saved = torch.load(
        check(captures[case["id"]]["file"]), weights_only=True, map_location="cpu"
    )
    rendered = base.checked_render(runtime, case, rendering)
    source = saved["source"].to("cuda:0").detach()
    plan = rendering.alignment_plan(
        saved["source_geometry"], rendered["geometry"], device="cuda:0"
    )
    adapter = adapter.to("cuda:0")
    optimizer = train_core.build_optimizer(adapter, torch)
    torch.cuda.reset_peak_memory_stats()
    observations: list[dict[str, Any]] = []
    sampling_errors: list[str] = []
    stop = threading.Event()

    def sample() -> None:
        while not stop.is_set():
            try:
                observations.append(guard.resources(protocol, admission=False))
            except BaseException as error:
                sampling_errors.append(f"{type(error).__name__}: {error}")
                return
            stop.wait(0.01)

    observations.append(guard.resources(protocol, admission=False))
    sampler = threading.Thread(
        target=sample, name="scratch-gpu-memory-sampler", daemon=True
    )
    sampler.start()
    try:
        row = train_core.train_step(
            runtime, adapter, source, plan, rendered, optimizer, torch
        )
    finally:
        stop.set()
        sampler.join(timeout=5.0)
    if sampler.is_alive():
        raise ValueError("scratch memory sampler did not stop")
    if sampling_errors:
        raise ValueError(f"scratch memory sampler failed closed: {sampling_errors}")
    optimizer_state_tensors = sum(len(state) for state in optimizer.state.values())
    resources = guard.resources(protocol, admission=False)
    observations.append(resources)
    memory = {
        "process_observation": resources,
        "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "torch_allocated_bytes": int(torch.cuda.memory_allocated()),
        "torch_reserved_bytes": int(torch.cuda.memory_reserved()),
        "process_samples": observations,
        "process_sample_count": len(observations),
        "maximum_sampled_own_bytes": max(
            int(sample["own_bytes"]) for sample in observations
        ),
    }
    ceiling = protocol["memory_preflight"]
    own = memory["maximum_sampled_own_bytes"]
    if (
        own > ceiling["process_ceiling_bytes"]
        or memory["torch_peak_allocated_bytes"] > ceiling["allocator_limit_bytes"]
        or memory["torch_peak_reserved_bytes"] > ceiling["allocator_limit_bytes"]
        or optimizer_state_tensors <= 0
    ):
        raise ValueError("scratch memory or Adam-state preflight failed")
    monitor({"stage": "scratch_update", "completed": 1, "total": 1})
    optimizer.zero_grad(set_to_none=True)
    del optimizer, adapter, source, plan, rendered, saved
    return {
        "case_id": case["id"],
        "row": row,
        "optimizer_state_tensor_entries": optimizer_state_tensors,
        "memory": memory,
        "passed": True,
        "weights_discarded": True,
    }


def initialize_and_scratch(
    protocol: Any,
    payload: Any,
    manifest: Any,
    captures: Any,
    output: Path,
    torch: Any,
    transformers: Any,
    monitor: Any,
) -> dict[str, Any]:
    import base_driver as base
    import resource_guard as guard
    import roster_runtime as roster
    import mesh_rendering as rendering

    out = output / "initialization_scratch"
    out.mkdir()
    runtime = roster.NativeRuntime(
        torch, transformers, rendering, manifest, "granite", "cuda:0"
    )
    before = roster.parameter_manifest(torch, runtime.model)
    write(out / "parameter-before.json", before)
    adapter = None
    try:
        pairs, declarations = _initialization_pairs(
            runtime, payload, captures, torch, monitor
        )
        adapter, report = _initialize(pairs, declarations, payload, torch)
        write(out / "initialization-report.json", report)
        scratch = _scratch(
            runtime, adapter, protocol, payload, captures, torch, guard, monitor
        )
        adapter = None
        write(out / "scratch-preflight.json", scratch)
        evidence = [
            {
                **declaration,
                "study_split": pair["study_split"],
                "source_prefix_ids": pair["source_prefix_ids"],
                "target_prefix_ids": pair["target_prefix_ids"],
                "source_geometry": pair["source_geometry"],
                "target_geometry": pair["target_geometry"],
                "target_native_prefix_proof": pair["target_native_prefix_proof"],
            }
            for pair, declaration in zip(pairs, declarations, strict=True)
        ]
        write(out / "initialization-evidence.json", evidence)
        write(
            out / "scratch-barrier.json",
            {
                "scratch_preflight_sha256": sha(out / "scratch-preflight.json"),
                "initialization_report_sha256": sha(out / "initialization-report.json"),
                "initialization_evidence_sha256": sha(
                    out / "initialization-evidence.json"
                ),
                "production_rebuild_required": True,
                "passed": True,
                "quality_certified": False,
            },
        )
        base.frozen_after(torch, runtime, before, out / "parameter-after.json")
        return {
            "pairs": pairs,
            "declarations": declarations,
            "report": report,
            "scratch": scratch,
            "model_manifest": before,
        }
    except BaseException as error:
        if adapter is not None:
            del adapter
        write(
            out / "stage-error.json",
            {"error": str(error), "traceback": traceback.format_exc()},
        )
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        base.cleanup(torch, runtime, out / "cleanup.json")


def train(
    runtime: Any,
    protocol: Any,
    payload: Any,
    manifest: Any,
    captures: Any,
    initialization: Any,
    output: Path,
    torch: Any,
    monitor: Any,
) -> dict[str, Any]:
    import base_driver as base
    import mesh_rendering as rendering
    import roster_runtime as roster
    import train_core

    out = output / "training"
    out.mkdir()
    adapter, rebuilt = _initialize(
        initialization["pairs"], initialization["declarations"], payload, torch
    )
    if rebuilt != initialization["report"]:
        raise ValueError("production initializer differs after scratch rebuild")
    adapter = adapter.to("cuda:0").train().requires_grad_(True)
    before = roster.parameter_manifest(torch, adapter)
    write(out / "adapter-before.json", before)
    checkpoints = {
        "0": save_checkpoint(adapter, 0, protocol, manifest, rebuilt, out, torch)
    }
    step_zero = load_endpoint(checkpoints["0"], 0, protocol, manifest, rebuilt, torch)
    if roster.parameter_manifest(torch, step_zero) != before:
        raise ValueError("saved initializer differs from rebuilt state")
    del adapter
    adapter = step_zero.train().requires_grad_(True)
    optimizer = train_core.build_optimizer(adapter, torch)
    by_id = {case["id"]: case for case in payload["cases"]}
    with (out / "updates.jsonl").open("x") as stream:

        def load_step(record: Any) -> tuple[Any, Any, Any]:
            case = by_id[record["case_id"]]
            if case["id"] not in payload["training_ids"]:
                raise ValueError("DEV entered optimization")
            saved = torch.load(
                check(captures[case["id"]]["file"]),
                weights_only=True,
                map_location="cpu",
            )
            rendered = base.checked_render(runtime, case, rendering)
            source = saved["source"].to("cuda:0").detach()
            plan = rendering.alignment_plan(
                saved["source_geometry"], rendered["geometry"], device="cuda:0"
            )
            return source, plan, rendered

        def row_sink(row: Any) -> None:
            row["source_file"] = captures[row["case_id"]]["file"]
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            monitor({"stage": "training", "completed": row["step"], "total": 128})

        summary = train_core.train_128(
            runtime,
            adapter,
            payload["training_order"],
            load_step,
            optimizer,
            torch,
            row_sink,
        )
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    adapter.eval().requires_grad_(False)
    after = roster.parameter_manifest(torch, adapter)
    write(out / "adapter-after.json", after)
    if not after["finite"] or before["manifest_sha256"] == after["manifest_sha256"]:
        raise ValueError("endpoint unchanged or nonfinite")
    checkpoints["128"] = save_checkpoint(
        adapter, 128, protocol, manifest, rebuilt, out, torch
    )
    reloaded = load_endpoint(
        checkpoints["128"], 128, protocol, manifest, rebuilt, torch
    )
    if roster.parameter_manifest(torch, reloaded) != after:
        raise ValueError("saved endpoint differs")
    del reloaded, adapter
    write(
        out / "training-summary.json",
        {
            **summary,
            "checkpoints": checkpoints,
            "initialization_sha256": _initialization_sha(rebuilt),
            "endpoint_manifest_sha256": after["manifest_sha256"],
            "sole_evaluation_step": 128,
            "quality_certified": False,
            "promotion_allowed": False,
        },
    )
    write(
        out / "ENDPOINT-FROZEN.json",
        {
            "unix": time.time(),
            "checkpoint": checkpoints["128"],
            "quality_certified": False,
            "validation_outcomes_observed": False,
        },
    )
    return checkpoints


def evaluate(
    runtime: Any,
    protocol: Any,
    payload: Any,
    manifest: Any,
    captures: Any,
    initialization: Any,
    output: Path,
    checkpoint: Any,
    label: str,
    torch: Any,
    monitor: Any,
) -> dict[str, Any]:
    import base_driver as base
    import resource_guard as guard
    import roster_runtime as roster
    import transfer_controls as controls
    from mesh_adapter import PositionAwareAdapter

    out = output / label
    out.mkdir()
    candidate = load_endpoint(
        checkpoint,
        {"parent": 0, "endpoint": 128}[label],
        protocol,
        manifest,
        initialization["report"],
        torch,
    )
    untrained, metadata = controls.build_untrained_control(
        candidate, PositionAwareAdapter, torch
    )
    adapters = (candidate, untrained)
    before = [roster.parameter_manifest(torch, value) for value in adapters]
    write(out / "adapter-before.json", before)
    write(out / "default-weight-control.json", metadata)
    cases = [
        case for case in payload["cases"] if case["id"] in payload["validation_ids"]
    ]
    if len(cases) != 32:
        raise ValueError("validation inventory changed")
    with (out / "measurements.jsonl").open("x") as stream:
        for index, case in enumerate(cases):
            with torch.no_grad():
                row = base.measure_case(
                    runtime, case, protocol, payload, captures, adapters, torch
                )
            row["endpoint"] = label
            row["checkpoint_sha256"] = checkpoint["sha256"]
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            monitor({"stage": label, "completed": index + 1, "total": 32})
    after = [roster.parameter_manifest(torch, value) for value in adapters]
    write(out / "adapter-after.json", after)
    if before != after:
        raise ValueError("evaluation changed frozen adapters")
    del adapters, candidate, untrained
    return {
        "rows": 32,
        "checkpoint": checkpoint,
        "measurements": guard.binding(out / "measurements.jsonl"),
    }


def recipient(
    protocol: Any,
    payload: Any,
    manifest: Any,
    captures: Any,
    initialization: Any,
    output: Path,
    torch: Any,
    transformers: Any,
    monitor: Any,
) -> None:
    import base_driver as base
    import mesh_rendering as rendering
    import roster_runtime as roster

    out = output / "recipient"
    out.mkdir()
    runtime = roster.NativeRuntime(
        torch, transformers, rendering, manifest, "granite", "cuda:0"
    )
    before = roster.parameter_manifest(torch, runtime.model)
    write(out / "parameter-before.json", before)
    try:
        checkpoints = train(
            runtime,
            protocol,
            payload,
            manifest,
            captures,
            initialization,
            out,
            torch,
            monitor,
        )
        if not (out / "training/ENDPOINT-FROZEN.json").is_file():
            raise ValueError("validation before freeze")
        results = {
            label: evaluate(
                runtime,
                protocol,
                payload,
                manifest,
                captures,
                initialization,
                out,
                checkpoints[key],
                label,
                torch,
                monitor,
            )
            for label, key in (("parent", "0"), ("endpoint", "128"))
        }
        base.frozen_after(torch, runtime, before, out / "parameter-after.json")
        write(
            out / "result.json",
            {
                "models_frozen": True,
                "source_files_unchanged": True,
                "results": results,
                "quality_certified": False,
                "promotion_allowed": False,
            },
        )
    except BaseException as error:
        write(
            out / "stage-error.json",
            {"error": str(error), "traceback": traceback.format_exc()},
        )
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        base.cleanup(torch, runtime, out / "cleanup.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol, payload = validate(args.protocol, args.protocol_sha256)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "validated": True,
                    "gpu_started": False,
                    "protocol_sha256": args.protocol_sha256,
                }
            )
        )
        return
    import resource_guard as guard

    lock = Path(protocol["lock"]["path"]).open("r+")
    stat = os.fstat(lock.fileno())
    if (stat.st_dev, stat.st_ino) != (
        protocol["lock"]["device"],
        protocol["lock"]["inode"],
    ):
        raise ValueError("persistent lock replaced")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = Path(protocol["output_root"]) / "run-v1"
    guard.ROOT = Path(protocol["output_root"])
    created = False
    try:
        admission = guard.resources(protocol, admission=True)
        output.mkdir(exist_ok=False)
        created = True
        write(
            output / "RUN.json",
            {
                "pid": os.getpid(),
                "unix": time.time(),
                "protocol_sha256": args.protocol_sha256,
                "admission": admission,
            },
        )
        os.environ.update(
            {
                "CUDA_VISIBLE_DEVICES": protocol["cuda"]["gpu_uuid"],
                "USE_TF": "0",
                "USE_FLAX": "0",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        import torch
        import transformers
        import base_driver as base

        for key, name in CODE_FILES.items():
            if key not in ("driver", "launch"):
                module = importlib.import_module(name[:-3])
                if (
                    module.__file__ is None
                    or Path(module.__file__).resolve()
                    != check(protocol["code"][key]).resolve()
                ):
                    raise ValueError("loaded module is not bound")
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
        torch.cuda.set_per_process_memory_fraction(
            protocol["cuda"]["allocator_limit_bytes"] / total, 0
        )
        torch.manual_seed(protocol["seed"])
        manifest = json.loads(check(protocol["manifest"]).read_text())
        projected = sum(
            case["render_checks"]["phi3"]["prefix_tokens"] * 32 * 6144 * 4
            for case in payload["cases"]
        )
        projected += 2 * 700_000_000 + (512 << 20)
        if (
            shutil.disk_usage(output).free
            < projected + protocol["cuda"]["disk_reserve_bytes"]
        ):
            raise ValueError("capture/checkpoint disk budget exceeds reserve")
        write(
            output / "disk-budget.json",
            {
                "projected_bytes": projected,
                "free_bytes": shutil.disk_usage(output).free,
            },
        )
        with (output / "resource-observations.jsonl").open("x") as stream:
            stage = "source"
            phase_start = time.monotonic()

            def monitor(progress: Any) -> None:
                if (
                    time.monotonic() - phase_start
                    > protocol["stage_timeout_seconds"][stage]
                ):
                    raise TimeoutError(f"{stage} time budget exhausted")
                stream.write(
                    json.dumps(
                        {
                            "unix": time.time(),
                            "progress": progress,
                            "resources": guard.resources(protocol, admission=False),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                stream.flush()

            captures = base.capture_sources(
                protocol, payload, manifest, output, torch, transformers, monitor
            )
            stage, phase_start = "initialization_scratch", time.monotonic()
            guard.resources(protocol, admission=True)
            initialization = initialize_and_scratch(
                protocol,
                payload,
                manifest,
                captures,
                output,
                torch,
                transformers,
                monitor,
            )
            if not json.loads(
                (output / "initialization_scratch/cleanup.json").read_text()
            )["strict_zero"]:
                raise ValueError("scratch cleanup barrier failed")
            stage, phase_start = "recipient", time.monotonic()
            guard.resources(protocol, admission=True)
            recipient(
                protocol,
                payload,
                manifest,
                captures,
                initialization,
                output,
                torch,
                transformers,
                monitor,
            )
        for record in [
            *protocol["code"].values(),
            protocol["manifest"],
            protocol["data"],
            protocol["plan"],
        ]:
            check(record)
        result = {
            "schema": RESULT_SCHEMA,
            "updates": 128,
            "source_captures": 160,
            "initialization_cases": 16,
            "scratch_updates": 1,
            "validation_cases_per_endpoint": 32,
            "protocol_sha256": args.protocol_sha256,
            "quality_certified": False,
            "promotion_allowed": False,
        }
        write(output / "result.json", result)
        write(
            output / "WORK-COMPLETE.json",
            {
                "unix": time.time(),
                "pid": os.getpid(),
                "result_sha256": sha(output / "result.json"),
                "protocol_sha256": args.protocol_sha256,
                "quality_certified": False,
                "promotion_allowed": False,
            },
        )
    except BaseException as error:
        if created:
            write(
                output / "FAILED.json",
                {
                    "unix": time.time(),
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                    "quality_certified": False,
                },
            )
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
