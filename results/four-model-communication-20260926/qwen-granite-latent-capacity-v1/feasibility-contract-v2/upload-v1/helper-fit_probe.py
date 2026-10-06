"""Bounded TRAIN-only Qwen3-to-Granite adapter fitting probe."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback
from typing import Any, Mapping, Sequence

CONFIG_SCHEMA = "qwen-granite-adapter-fit-config/v1"
RESULT_SCHEMA = "qwen-granite-adapter-fit-result/v1"
FLAGS = {
    k: False
    for k in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
HELPERS = {
    "roster_runtime",
    "resource_guard",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
    "mesh_adapter",
    "selected_layer_training",
    "train_core",
    "objective_switch",
    "transfer_controls",
}
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "helpers",
    "data",
    "selection",
    "manifest",
    "plan",
    "plan_approval",
    "source_feasibility_acceptance",
    "precision_acceptance",
    "code",
    "cuda",
    "lock",
    "output_root",
    "timeout_seconds",
    "models",
    "dimensions",
    "training",
    "parity",
    "fit_gate",
    "tensor_budget",
    "storage_plan",
    "flags",
}
DIMENSIONS = {
    "source_layers": 36,
    "source_width": 2048,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
PARAMETERS = 69_079_040
UPDATES = 64
FIT_CASES = 4
INIT_CASES = 16
TIMEOUT = 1200
INNER_TIMEOUT = 1140
BASELINE_FLOOR = 1e-7
SOURCE_IDENTITY = (
    "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
)
SOURCE_ARTIFACT = "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553"
TARGET_IDENTITY = (
    "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
)
TARGET_ARTIFACT = "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"


class FitProbeError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise FitProbeError("file binding fields changed")
    p = Path(str(value["path"]))
    if (
        not p.is_absolute()
        or not p.is_file()
        or p.is_symlink()
        or p.stat().st_size != value["bytes"]
        or sha256(p) != value["sha256"]
    ):
        raise FitProbeError(f"bound input changed: {p}")
    return p


def write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    return binding(path)


def _disk_guard(config: Mapping[str, Any], directory: Path, next_bytes: int) -> None:
    reserve = int(config["tensor_budget"]["disk_reserve_bytes"])
    if next_bytes <= 0 or shutil.disk_usage(directory).free < next_bytes + reserve:
        raise FitProbeError("tensor write would consume the fixed disk reserve")


def append(path: Path, value: Any) -> None:
    with path.open("a") as f:
        f.write(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )
        f.flush()
        os.fsync(f.fileno())


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise FitProbeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_layer_mapping(mods: Mapping[str, Any]) -> tuple[int, ...]:
    selected = mods.get("selected_layer_training")
    expected = tuple(
        round(i * (DIMENSIONS["source_layers"] - 1) / (DIMENSIONS["target_layers"] - 1))
        for i in range(DIMENSIONS["target_layers"])
    )
    if (
        selected is None
        or getattr(selected, "DIMENSIONS", None) != DIMENSIONS
        or tuple(selected.mapping_for("normalized_depth")) != expected
    ):
        raise FitProbeError("selected-layer helper geometry or normalized-depth map changed")
    return expected


def _ids(value: Any, count: int, label: str) -> list[str]:
    if (
        not isinstance(value, list)
        or len(value) != count
        or len(set(value)) != count
        or any(not isinstance(x, str) or not x for x in value)
    ):
        raise FitProbeError(f"{label} changed")
    return value


def _is_subset(expected: Any, actual: Any) -> bool:
    if isinstance(expected, Mapping):
        return isinstance(actual, Mapping) and all(
            key in actual and _is_subset(value, actual[key])
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(expected) == len(actual)
            and all(
                _is_subset(left, right)
                for left, right in zip(expected, actual, strict=True)
            )
        )
    return expected == actual


def validate_config(
    config: Mapping[str, Any], path: Path, claimed: str
) -> dict[str, Any]:
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or sha256(path) != claimed
    ):
        raise FitProbeError("config contract or SHA changed")
    if (
        config.get("worker_id") != "gh200"
        or config.get("seed") != 2026100222
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("training")
        != {"updates": 64, "epochs": 16, "cases": 4, "objective": "pure_kl"}
        or config.get("flags") != FLAGS
    ):
        raise FitProbeError("fixed execution contract changed")
    if set(config.get("helpers", {})) != HELPERS or set(config.get("code", {})) != {
        "driver",
        "launcher",
    }:
        raise FitProbeError("helper/code inventory changed")
    for x in [
        *config["helpers"].values(),
        *config["code"].values(),
        config["data"],
        config["selection"],
        config["manifest"],
        config["plan"],
        config["plan_approval"],
        config["source_feasibility_acceptance"],
        config["precision_acceptance"],
        config["storage_plan"],
    ]:
        check(x)
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise FitProbeError("active driver is not bound")
    if config.get("dimensions") != DIMENSIONS:
        raise FitProbeError("adapter dimensions changed")
    selection = json.loads(check(config["selection"]).read_text())
    if selection.get("schema") != "qwen-granite-adapter-fit-selection/v1":
        raise FitProbeError("selection schema changed")
    initialization_ids = _ids(
        selection.get("initialization_ids"), INIT_CASES, "initialization IDs"
    )
    fit_case_ids = _ids(selection.get("fit_ids"), FIT_CASES, "fit IDs")
    if (
        set(initialization_ids) & set(fit_case_ids)
        or selection.get("ordered_union_ids") != initialization_ids + fit_case_ids
        or selection.get("schedule") != [fit_case_ids[i % 4] for i in range(64)]
    ):
        raise FitProbeError("selection order or schedule changed")
    if config.get("parity") != {
        "kl_maximum": 1e-5,
        "nll_delta_maximum": 1e-4,
        "argmax_matches": 64,
    }:
        raise FitProbeError("parity thresholds changed")
    if config.get("fit_gate") != {
        "numerical_floor": BASELINE_FLOOR,
        "minimum_valid_kl": -1e-5,
        "relative_endpoint_maximum": 0.90,
        "positive_cases_minimum": 3,
    }:
        raise FitProbeError("fit gate changed")
    if config.get("tensor_budget") != {
        "new_tensor_bytes_maximum": 30 << 30,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise FitProbeError("tensor budget changed")
    if config.get("cuda") != {
        "device": "cuda:0",
        "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
        "protected_pid": 25085,
        "minimum_free_bytes": 50 << 30,
        "allocator_limit_bytes": 44 << 30,
        "process_ceiling_bytes": 43 << 30,
        "disk_reserve_bytes": 30 << 30,
        "minimum_host_available_bytes": 64 << 30,
        "process_rss_ceiling_bytes": 64 << 30,
    }:
        raise FitProbeError("CUDA resource contract changed")
    if config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769,
        "inode": 19190451,
    }:
        raise FitProbeError("persistent lock contract changed")
    if (
        config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/qwen-granite-adapter-fit-map-retry-v1/attempt-v1"
    ):
        raise FitProbeError("output root changed")
    if config.get("models") != {
        "source": {
            "alias": "qwen3",
            "identity": SOURCE_IDENTITY,
            "artifact_manifest_sha256": SOURCE_ARTIFACT,
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "target": {
            "alias": "granite",
            "identity": TARGET_IDENTITY,
            "artifact_manifest_sha256": TARGET_ARTIFACT,
            "load_dtype": "bfloat16",
            "execution_dtype": "float32",
        },
    }:
        raise FitProbeError("model precision contract changed")
    payload = json.loads(check(config["data"]).read_text())
    if (
        payload.get("schema") != "qwen-granite-adapter-fit-data/v1"
        or payload.get("source_alias") != "qwen3"
        or payload.get("target_alias") != "granite"
        or payload.get("scored_tokens") != 64
        or payload.get("selection_rule")
        != "Same frozen exposed TRAIN article IDs as accepted OLMo fit; no outcomes used for selection"
        or any(payload.get(key) is not False for key in FLAGS)
    ):
        raise FitProbeError("bounded data contract changed")
    rows = payload.get("cases")
    if not isinstance(rows, list) or len(rows) != INIT_CASES + FIT_CASES:
        raise FitProbeError("20-case data inventory changed")
    indexed = {row.get("id"): row for row in rows if isinstance(row, Mapping)}
    wanted = initialization_ids + fit_case_ids
    if len(indexed) != INIT_CASES + FIT_CASES or set(indexed) != set(wanted) or any(
        case not in indexed or indexed[case].get("study_split") != "training"
        for case in wanted
    ):
        raise FitProbeError("TRAIN-only cohorts changed")
    if selection.get("dataset", {}).get("sha256") != config["data"]["sha256"]:
        raise FitProbeError("selection/data binding changed")
    selected_rows = selection.get("cases")
    if (
        not isinstance(selected_rows, list)
        or len(selected_rows) != len(wanted)
        or any(
            not _is_subset(row, indexed[case_id])
            for case_id, row in zip(wanted, selected_rows, strict=True)
        )
    ):
        raise FitProbeError("selected case rows differ from frozen dataset")
    source_prefix_tokens = sum(
        int(indexed[case_id]["render_checks"]["qwen3"]["prefix_ids"]["count"])
        for case_id in wanted
    )
    target_initializer_prefix_tokens = sum(
        int(indexed[case_id]["render_checks"]["granite"]["prefix_ids"]["count"])
        for case_id in initialization_ids
    )
    source_capture_bytes = source_prefix_tokens * 36 * 2048 * 4
    target_capture_bytes = target_initializer_prefix_tokens * 40 * 2048 * 4
    checkpoint_state_bytes = 278_282_560
    three_checkpoint_bytes = 3 * checkpoint_state_bytes
    native_fit_logit_upper_bound_bytes = 2 * FIT_CASES * 64 * 65_536 * 4
    optional_optimizer_checkpoint_bytes = 2 * PARAMETERS * 4
    raw_tensor_bytes = (
        source_capture_bytes
        + target_capture_bytes
        + native_fit_logit_upper_bound_bytes
        + three_checkpoint_bytes
        + optional_optimizer_checkpoint_bytes
    )
    serialized_tensor_bytes = math.ceil(raw_tensor_bytes * 1.10) + 43 * (2 << 20)
    storage = json.loads(check(config["storage_plan"]).read_text())
    if (
        storage.get("schema") != "qwen-granite-adapter-fit-storage-admission-plan/v1"
        or storage.get("selection_sha256") != config["selection"]["sha256"]
        or storage.get("source_prefix_tokens") != source_prefix_tokens
        or storage.get("target_initializer_prefix_tokens")
        != target_initializer_prefix_tokens
        or storage.get("source_capture_bytes") != source_capture_bytes
        or storage.get("native_initializer_target_capture_bytes")
        != target_capture_bytes
        or storage.get("checkpoint_state_bytes") != checkpoint_state_bytes
        or storage.get("three_checkpoint_bytes") != three_checkpoint_bytes
        or storage.get("native_fit_logit_upper_bound_bytes")
        != native_fit_logit_upper_bound_bytes
        or storage.get("conservative_includes_optional_optimizer_checkpoint_bytes")
        != optional_optimizer_checkpoint_bytes
        or storage.get("raw_tensor_bytes_upper_estimate") != raw_tensor_bytes
        or storage.get("serialized_tensor_bytes_upper_estimate")
        != serialized_tensor_bytes
        or storage.get("new_tensor_budget_bytes") != 30 << 30
        or storage.get("separate_disk_reserve_bytes") != 30 << 30
    ):
        raise FitProbeError("storage admission plan changed")
    return {**payload, "_fit_selection": selection}


def fit_gate(start: Sequence[float], end: Sequence[float]) -> dict[str, Any]:
    if (
        len(start) != FIT_CASES
        or len(end) != FIT_CASES
        or any(not math.isfinite(float(x)) for x in [*start, *end])
    ):
        raise FitProbeError("fit KL inputs changed")
    if any(float(x) < -1e-5 for x in [*start, *end]):
        raise FitProbeError("mapped KL is below the frozen roundoff tolerance")
    s = sum(map(float, start)) / FIT_CASES
    e = sum(map(float, end)) / FIT_CASES
    positive = sum(float(a) > float(b) for a, b in zip(start, end, strict=True))
    reduction = s - e
    floor = all(abs(float(x)) <= BASELINE_FLOOR for x in [*start, *end])
    improved = s > BASELINE_FLOOR and e <= 0.90 * s and positive >= 3
    classification = (
        "FIT_AT_NUMERICAL_FLOOR"
        if floor
        else "FIT_IMPROVED"
        if improved
        else "FIT_NOT_DEMONSTRATED"
    )
    return {
        "baseline_assessable": s > BASELINE_FLOOR,
        "mean_kl_start": s,
        "mean_kl_end": e,
        "mean_kl_reduction": reduction,
        "endpoint_to_start_ratio": None if s == 0 else e / s,
        "positive_cases": positive,
        "passed": floor or improved,
        "classification": classification,
    }


def training_schedule(case_ids: Sequence[str]) -> list[dict[str, Any]]:
    if len(case_ids) != FIT_CASES or len(set(case_ids)) != FIT_CASES:
        raise FitProbeError("fit case schedule changed")
    return [
        {"step": i + 1, "epoch": i // FIT_CASES + 1, "case_id": case_ids[i % FIT_CASES]}
        for i in range(UPDATES)
    ]


def optimizer_state_proof(optimizer: Any, adapter: Any, torch: Any) -> dict[str, Any]:
    parameters = [
        parameter for parameter in adapter.parameters() if parameter.requires_grad
    ]
    if set(optimizer.state) != set(parameters):
        raise FitProbeError("AdamW state inventory changed after the first update")
    for parameter in parameters:
        state = optimizer.state[parameter]
        if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise FitProbeError("AdamW state fields changed")
        if (
            tuple(state["exp_avg"].shape) != tuple(parameter.shape)
            or tuple(state["exp_avg_sq"].shape) != tuple(parameter.shape)
            or state["exp_avg"].dtype != parameter.dtype
            or state["exp_avg_sq"].dtype != parameter.dtype
            or state["exp_avg"].device != parameter.device
            or state["exp_avg_sq"].device != parameter.device
            or not bool(torch.isfinite(state["exp_avg"]).all())
            or not bool(torch.isfinite(state["exp_avg_sq"]).all())
            or not bool(torch.isfinite(state["step"]).all())
            or float(state["step"].item()) != 1.0
        ):
            raise FitProbeError("AdamW state geometry or finiteness changed")
    group = optimizer.param_groups
    if len(group) != 1:
        raise FitProbeError("AdamW parameter groups changed")
    observed = {
        "lr": float(group[0]["lr"]),
        "eps": float(group[0]["eps"]),
        "weight_decay": float(group[0]["weight_decay"]),
        "foreach": group[0]["foreach"],
        "betas": list(group[0]["betas"]),
    }
    if observed != {
        "lr": 1e-5,
        "eps": 1e-6,
        "weight_decay": 0.01,
        "foreach": False,
        "betas": [0.9, 0.999],
    }:
        raise FitProbeError("AdamW hyperparameters changed")
    return {
        "schema": "qwen-granite-adapter-fit-optimizer-state/v1",
        "step": 1,
        "trainable_parameters": len(parameters),
        "state_entries": len(optimizer.state),
        "hyperparameters": observed,
        "finite": True,
        **FLAGS,
    }


def _render(runtime: Any, case: Mapping[str, Any], rendering: Any) -> dict[str, Any]:
    rendered = rendering.render_natural(runtime.tokenizer, case, scored_tokens=64)
    expected = case["render_checks"][runtime.alias]
    for key in ("prefix_ids", "continuation_ids", "target_ids"):
        values = rendered[key]
        if (
            len(values) != expected[key]["count"]
            or canonical(values) != expected[key]["sha256"]
        ):
            raise FitProbeError(f"{runtime.alias} tokenization changed")
    return rendered


def _cleanup(torch: Any, roster: Any, runtime: Any, path: Path) -> dict[str, Any]:
    receipt = roster._final_cleanup(torch, runtime)
    write(path, receipt)
    if receipt.get("strict_zero") is not True:
        raise FitProbeError("CUDA allocations survived cleanup")
    return receipt


def _manifest(torch: Any, roster: Any, module: Any) -> dict[str, Any]:
    return roster.parameter_manifest(torch, module)


def _seeded_control_proof(parent: Any, control: Any, torch: Any) -> dict[str, Any]:
    parent_state = parent.state_dict()
    control_state = control.state_dict()
    if set(parent_state) != set(control_state):
        raise FitProbeError("seeded control state inventory changed")
    equal = all(
        bool(
            torch.equal(
                parent_state[name].detach().cpu(), control_state[name].detach().cpu()
            )
        )
        for name in parent_state
    )
    no_alias = all(
        parent_state[name].data_ptr() != control_state[name].data_ptr()
        for name in parent_state
    )
    if not equal or not no_alias or type(parent) is not type(control):
        raise FitProbeError("seeded control differs from or aliases pre-init treatment")
    return {
        "schema": "qwen-granite-adapter-fit-seeded-control-proof/v1",
        "adapter_class": type(parent).__name__,
        "dimensions": DIMENSIONS,
        "mapping": "normalized_depth",
        "seed": 2026100222,
        "state_rows": len(parent_state),
        "pre_initialization_state_equal": True,
        "storage_aliased": False,
        "original_normalization_preserved": True,
        **FLAGS,
    }


def resource_row(
    config: Mapping[str, Any], guard: Any, torch: Any, stage: str
) -> dict[str, Any]:
    row = {
        "stage": stage,
        **guard.resources(dict(config), admission=False),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }
    if (
        row["peak_allocated_bytes"] > config["cuda"]["allocator_limit_bytes"]
        or row["peak_reserved_bytes"] > config["cuda"]["allocator_limit_bytes"]
    ):
        raise FitProbeError("CUDA allocator limit exceeded")
    if config["cuda"]["protected_pid"] not in {
        item["pid"] for item in row["processes"]
    }:
        raise FitProbeError("protected GPU service is absent")
    return row


def _load_capture(record: Mapping[str, Any], torch: Any) -> dict[str, Any]:
    value = record.get("file")
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise FitProbeError("fresh source capture binding changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != value["bytes"]
    ):
        raise FitProbeError("fresh source capture physical identity changed")
    return torch.load(path, map_location="cpu", weights_only=True)


def capture_sources(
    config: Mapping[str, Any],
    payload: Mapping[str, Any],
    manifest: Mapping[str, Any],
    out: Path,
    mods: Mapping[str, Any],
    torch: Any,
    transformers: Any,
    resources: Path | None = None,
) -> dict[str, Any]:
    roster, rendering, runtime_api, architectures, scoring = (
        mods["roster_runtime"],
        mods["mesh_rendering"],
        mods["transfer_runtime"],
        mods["mesh_architectures"],
        mods["continuation_scoring"],
    )
    runtime = roster.NativeRuntime.__new__(roster.NativeRuntime)
    runtime.trace = []
    runtime.last_answer_evidence = None
    primary: BaseException | None = None
    before: dict[str, Any] | None = None
    captures: dict[str, Any] = {}
    load_started = time.perf_counter()
    try:
        roster.NativeRuntime.__init__(
            runtime, torch, transformers, rendering, manifest, "qwen3", "cuda:0"
        )
        runtime.geometry = architectures.geometry(runtime.model)
        roster._validate_execution_domain(torch, runtime.model)
        if (
            runtime.identity != SOURCE_IDENTITY
            or runtime.model_artifacts_sha256 != SOURCE_ARTIFACT
        ):
            raise FitProbeError("source model identity changed")
        model_load_seconds = time.perf_counter() - load_started
        before = _manifest(torch, roster, runtime.model)
        write(out / "parameter-before.json", before)
        if resources is not None:
            append(
                resources,
                resource_row(
                    config, mods["resource_guard"], torch, "source-model-loaded"
                ),
            )
        indexed = {r["id"]: r for r in payload["cases"]}
        ids = payload["_fit_selection"]["ordered_union_ids"]
        for i, case_id in enumerate(ids):
            case = indexed[case_id]
            rendered = _render(runtime, case, rendering)
            started = time.perf_counter()
            source = runtime_api.capture_source(runtime, rendered).detach().cpu()
            seconds = time.perf_counter() - started
            proof = scoring.validate_prefill(
                runtime.trace,
                rendered["prefix_ids"],
                model_id="qwen3",
                purpose="source-prefix-capture",
            )
            if list(source.shape) != [36, len(rendered["prefix_ids"]), 2048]:
                raise FitProbeError("Qwen source geometry changed")
            p = out / f"{i:02d}.pt"
            _disk_guard(
                config, out, int(source.numel() * source.element_size()) + (2 << 20)
            )
            with p.open("xb") as f:
                torch.save(
                    {
                        "source": source,
                        "case_id": case_id,
                        "article_sha256": case["article_sha256"],
                        "source_geometry": rendered["geometry"],
                        "prefix_ids": rendered["prefix_ids"],
                        "prefix_sha256": rendered["prefix_sha256"],
                        "source_only_trace": list(runtime.trace),
                        "prefill_proof": proof,
                    },
                    f,
                )
            captures[case_id] = {
                "file": binding(p),
                "shape": list(source.shape),
                "dtype": str(source.dtype),
                "article_sha256": case["article_sha256"],
                "source_model_identity": runtime.identity,
                "source_artifact_manifest_sha256": runtime.model_artifacts_sha256,
                "source_geometry": rendered["geometry"],
                "prefix_ids_sha256": canonical(rendered["prefix_ids"]),
                "source_only_trace": list(runtime.trace),
                "prefill_proof": proof,
                "source_prefill_seconds": seconds,
            }
            if resources is not None:
                append(
                    resources,
                    resource_row(
                        config,
                        mods["resource_guard"],
                        torch,
                        f"source-capture-{i + 1}",
                    ),
                )
            del source
        after = _manifest(torch, roster, runtime.model)
        write(out / "parameter-after.json", after)
        if before != after:
            raise FitProbeError("source model changed")
        write(out / "captures.json", captures)
        write(
            out / "timings.json",
            {
                "schema": "qwen-granite-adapter-fit-source-timings/v1",
                "model_load_seconds": model_load_seconds,
                "capture_seconds": sum(
                    float(row["source_prefill_seconds"]) for row in captures.values()
                ),
                **FLAGS,
            },
        )
        return captures
    except BaseException as error:
        primary = error
        write(
            out / "stage-error.json",
            {
                "error_type": type(error).__name__,
                "error_message": str(error),
                "traceback": traceback.format_exc(),
                **FLAGS,
            },
        )
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        try:
            if hasattr(runtime, "model"):
                _cleanup(torch, roster, runtime, out / "cleanup.json")
        except BaseException as cleanup_error:
            write(
                out / "cleanup-error.json",
                {
                    "error_type": type(cleanup_error).__name__,
                    "error_message": str(cleanup_error),
                    **FLAGS,
                },
            )
            if primary is None:
                raise


def _adapter_and_initialization(
    config: Mapping[str, Any],
    payload: Mapping[str, Any],
    manifest: Mapping[str, Any],
    captures: Mapping[str, Any],
    loaded: Mapping[str, Mapping[str, Any]],
    out: Path,
    training: Path,
    mods: Mapping[str, Any],
    torch: Any,
    transformers: Any,
) -> tuple[Any, Any, Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    roster, rendering, architectures = (
        mods["roster_runtime"],
        mods["mesh_rendering"],
        mods["mesh_architectures"],
    )
    selected, mesh = mods["selected_layer_training"], mods["mesh_adapter"]
    runtime = None
    adapter = None
    seeded_untrained = None
    primary: BaseException | None = None
    load_started = time.perf_counter()
    try:
        runtime = selected.build_bf16_runtime(
            manifest["models"]["granite"],
            torch=torch,
            transformers=transformers,
            rendering=rendering,
            roster=roster,
        )
        roster._validate_execution_domain(torch, runtime.model)
        if (
            runtime.identity != TARGET_IDENTITY
            or runtime.model_artifacts_sha256 != TARGET_ARTIFACT
        ):
            raise FitProbeError("target model identity changed")
        target_model_load_seconds = time.perf_counter() - load_started
        before = _manifest(torch, roster, runtime.model)
        write(out / "model-before.json", before)
        indexed = {r["id"]: r for r in payload["cases"]}
        pairs = []
        declarations = []
        target_captures: dict[str, Any] = {}
        native_logits: dict[str, Any] = {}
        target_capture_started = time.perf_counter()
        for case_id in payload["_fit_selection"]["initialization_ids"]:
            cache = target = aligned = None
            try:
                case = indexed[case_id]
                saved = loaded[case_id]
                rendered = _render(runtime, case, rendering)
                cache = mods["transfer_runtime"].prefix_cache(
                    runtime, rendered, "initialization_native_prefix"
                )
                prefill_proof = mods["continuation_scoring"].validate_prefill(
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
                target_path = out / f"target-{len(target_captures):02d}.pt"
                _disk_guard(
                    config,
                    out,
                    int(target.numel() * target.element_size()) + (2 << 20),
                )
                with target_path.open("xb") as stream:
                    torch.save(
                        {
                            "schema": "qwen-granite-adapter-fit-target-capture/v1",
                            "case_id": case_id,
                            "article_sha256": case["article_sha256"],
                            "target": target,
                            "target_geometry": rendered["geometry"],
                            "prefix_ids": rendered["prefix_ids"],
                            "source_trace": list(runtime.trace),
                            "prefill_proof": prefill_proof,
                            "target_model_identity": runtime.identity,
                            "target_artifact_manifest_sha256": runtime.model_artifacts_sha256,
                        },
                        stream,
                    )
                target_captures[case_id] = {
                    "file": binding(target_path),
                    "shape": list(target.shape),
                    "dtype": str(target.dtype),
                    "article_sha256": case["article_sha256"],
                    "target_geometry": rendered["geometry"],
                    "prefix_ids_sha256": canonical(rendered["prefix_ids"]),
                    "source_trace": list(runtime.trace),
                    "prefill_proof": prefill_proof,
                }
                plan = rendering.alignment_plan(
                    saved["source_geometry"], rendered["geometry"], device="cpu"
                )
                aligned = plan.to_dense() @ saved["source"].float()
                pairs.append({"source": aligned, "target": target})
                declarations.append(
                    {
                        "case_id": case_id,
                        "article_sha256": case["article_sha256"],
                        "source_tokens": int(saved["source"].shape[1]),
                        "target_tokens": int(target.shape[1]),
                        "alignment_edges": int(plan.weight.numel()),
                    }
                )
            finally:
                cache = target = aligned = None
                gc.collect()
                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
        target_capture_seconds = time.perf_counter() - target_capture_started
        native_logits_started = time.perf_counter()
        for case_id in payload["_fit_selection"]["fit_ids"]:
            logits = cpu_logits = None
            try:
                case = indexed[case_id]
                rendered = _render(runtime, case, rendering)
                logits = mods["transfer_runtime"].continuation_logits(
                    runtime, rendered, purpose="frozen_native_full"
                )
                proof = mods["continuation_scoring"].validate_execution(
                    runtime.trace,
                    len(rendered["prefix_ids"]),
                    rendered["continuation_ids"],
                    execution_kind="native_full",
                    prefix_ids=rendered["prefix_ids"],
                    model_id="granite",
                    purpose="frozen_native_full",
                )
                logits_path = out / f"native-logits-{len(native_logits):02d}.pt"
                cpu_logits = logits.detach().float().cpu()
                _disk_guard(
                    config,
                    out,
                    int(cpu_logits.numel() * cpu_logits.element_size()) + (2 << 20),
                )
                with logits_path.open("xb") as stream:
                    torch.save(
                        {
                            "schema": "qwen-granite-adapter-fit-native-logits/v1",
                            "case_id": case_id,
                            "article_sha256": case["article_sha256"],
                            "logits": cpu_logits,
                            "trace": list(runtime.trace),
                            "execution_proof": proof,
                            "target_ids": rendered["target_ids"],
                        },
                        stream,
                    )
                native_logits[case_id] = {
                    "file": binding(logits_path),
                    "shape": list(cpu_logits.shape),
                    "dtype": str(cpu_logits.dtype),
                    "article_sha256": case["article_sha256"],
                    "trace": list(runtime.trace),
                    "execution_proof": proof,
                    "logits": cpu_logits,
                }
            finally:
                logits = cpu_logits = None
                gc.collect()
                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
        native_logits_seconds = time.perf_counter() - native_logits_started
        target_manifest = write(out / "target-captures.json", target_captures)
        native_manifest_rows = {
            case_id: {key: value for key, value in row.items() if key != "logits"}
            for case_id, row in native_logits.items()
        }
        native_manifest = write(out / "native-logits.json", native_manifest_rows)
        write(
            out / "CAPTURES-FROZEN.json",
            {
                "schema": "qwen-granite-adapter-fit-captures-frozen/v1",
                "source_captures": binding(out.parent / "source" / "captures.json"),
                "target_captures": target_manifest,
                "native_logits": native_manifest,
                "source_cases": 20,
                "target_cases": 16,
                "native_logit_cases": 4,
                "initialization_observed": False,
                "training_observed": False,
                **FLAGS,
            },
        )
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        adapter_class = selected.mapped_adapter_class(
            mesh.PositionAwareAdapter, "normalized_depth", torch
        )
        adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config["seed"])
            seeded_untrained = adapter_class(**DIMENSIONS).to(
                device="cpu", dtype=torch.float32
            )
        control_proof = _seeded_control_proof(adapter, seeded_untrained, torch)
        write(out / "seeded-control-proof.json", control_proof)
        pre_init_manifest = _manifest(torch, roster, adapter)
        write(out / "pre-initialization-adapter.json", pre_init_manifest)
        untrained_metadata = _save_checkpoint(
            seeded_untrained,
            "seeded-untrained",
            0,
            training,
            config,
            mods,
            torch,
        )
        if sum(p.numel() for p in adapter.parameters()) != PARAMETERS:
            raise FitProbeError("adapter parameter count changed")
        rows_path = out / "layer-evidence.jsonl"
        with rows_path.open("x") as stream:

            def sink(row: Mapping[str, Any]) -> None:
                stream.write(
                    json.dumps(dict(row), sort_keys=True, allow_nan=False) + "\n"
                )
                stream.flush()
                os.fsync(stream.fileno())

            initialization_started = time.perf_counter()
            reports, rows = selected.initialize_mapped_cuda_fp64(
                adapter,
                pairs,
                label="normalized_depth",
                torch=torch,
                evidence_sink=sink,
            )
            initialization_seconds = time.perf_counter() - initialization_started
        adapter.to("cuda:0", dtype=torch.float32)
        report = {
            "schema": "qwen-granite-adapter-fit-initialization/v1",
            "case_ids": payload["_fit_selection"]["initialization_ids"],
            "declarations": declarations,
            "reports": reports,
            "layers": len(rows),
            "mapping": list(selected.mapping_for("normalized_depth")),
            "adapter_manifest": _manifest(torch, roster, adapter),
            "pre_initialization_adapter": binding(
                out / "pre-initialization-adapter.json"
            ),
            "seeded_control_proof": binding(out / "seeded-control-proof.json"),
            "load_precision_evidence": runtime.load_precision_evidence,
            "timings": {
                "target_model_load_seconds": target_model_load_seconds,
                "target_capture_seconds": target_capture_seconds,
                "native_logits_seconds": native_logits_seconds,
                "initialization_seconds": initialization_seconds,
            },
            **FLAGS,
        }
        write(out / "report.json", report)
        after = _manifest(torch, roster, runtime.model)
        write(out / "model-after.json", after)
        if before != after:
            raise FitProbeError("target model changed during initialization")
        seeded_untrained.to("cuda:0", dtype=torch.float32).eval().requires_grad_(False)
        return (
            runtime,
            adapter,
            seeded_untrained,
            report,
            untrained_metadata,
            native_logits,
        )
    except BaseException as error:
        primary = error
        write(
            out / "stage-error.json",
            {
                "error_type": type(error).__name__,
                "error_message": str(error),
                "traceback": traceback.format_exc(),
                **FLAGS,
            },
        )
        traceback.clear_frames(error.__traceback__)
        for value in (adapter, seeded_untrained):
            if value is not None:
                value.to("cpu")
        adapter = seeded_untrained = None
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        if runtime is not None:
            try:
                _cleanup(torch, roster, runtime, out / "cleanup.json")
            except BaseException as cleanup_error:
                write(
                    out / "cleanup-error.json",
                    {
                        "error_type": type(cleanup_error).__name__,
                        "error_message": str(cleanup_error),
                        **FLAGS,
                    },
                )
        raise primary


def _save_checkpoint(
    adapter: Any,
    label: str,
    step: int,
    out: Path,
    config: Mapping[str, Any],
    mods: Mapping[str, Any],
    torch: Any,
) -> dict[str, Any]:
    roster = mods["roster_runtime"]
    p = out / f"adapter-{label}.pt"
    payload = {
        "schema": "qwen-granite-adapter-fit-checkpoint/v1",
        "label": label,
        "step": step,
        "dimensions": DIMENSIONS,
        "mapping": "normalized_depth",
        "seed": config["seed"],
        "objective": "pure_kl",
        "state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
        **FLAGS,
    }
    checkpoint_tensor_bytes = sum(
        int(value.numel() * value.element_size())
        for value in payload["state_dict"].values()
    )
    _disk_guard(config, out, checkpoint_tensor_bytes + (8 << 20))
    with p.open("xb") as f:
        torch.save(payload, f)
    metadata = {k: v for k, v in payload.items() if k != "state_dict"} | {
        "checkpoint": binding(p),
        "adapter_manifest": _manifest(torch, roster, adapter),
    }
    write(out / f"adapter-{label}.json", metadata)
    return metadata


def _measure(
    runtime: Any,
    case: Mapping[str, Any],
    payload: Mapping[str, Any],
    captures: Mapping[str, Any],
    loaded: Mapping[str, Mapping[str, Any]],
    native_refs: Mapping[str, Mapping[str, Any]],
    adapter: Any,
    untrained: Any,
    wrong_id: str,
    config: Mapping[str, Any],
    mods: Mapping[str, Any],
    torch: Any,
) -> dict[str, Any]:
    rendering, architectures, mesh, scoring, runtime_api, controls = (
        mods["mesh_rendering"],
        mods["mesh_architectures"],
        mods["mesh_adapter"],
        mods["continuation_scoring"],
        mods["transfer_runtime"],
        mods["transfer_controls"],
    )
    rendered = _render(runtime, case, rendering)
    native = native_refs[case["id"]]["logits"].to("cuda:0")
    cache = runtime_api.prefix_cache(runtime, rendered, "native_prefix")
    prefix_trace = list(runtime.trace)
    prefix_proof = scoring.validate_prefill(
        runtime.trace,
        rendered["prefix_ids"],
        model_id="granite",
        purpose="native_prefix",
    )
    cached = runtime_api.continuation_logits(runtime, rendered, cache, "native_cached")
    cached_trace = list(runtime.trace)
    cached_proof = scoring.validate_execution(
        runtime.trace,
        len(rendered["prefix_ids"]),
        rendered["continuation_ids"],
        execution_kind="cached_suffix",
        model_id="granite",
        purpose="native_cached",
    )
    native_metrics = scoring.score_logits(native, cached, rendered["target_ids"], torch)
    parity = {
        "kl": native_metrics["kl_native_to_arm"],
        "nll_delta": native_metrics["nll_delta"],
        "argmax_matches": int((native.argmax(-1) == cached.argmax(-1)).sum().item()),
    }
    parity["passed"] = (
        abs(parity["kl"]) <= config["parity"]["kl_maximum"]
        and abs(parity["nll_delta"]) <= config["parity"]["nll_delta_maximum"]
        and parity["argmax_matches"] == 64
    )
    if not parity["passed"]:
        raise FitProbeError("native parity failed")
    arms = {
        "native_cached": {
            "metrics": native_metrics,
            "parity": parity,
            "prefix_trace": prefix_trace,
            "prefix_proof": prefix_proof,
            "suffix_trace": cached_trace,
            "suffix_proof": cached_proof,
            "frozen_native_reference": native_refs[case["id"]]["file"],
        }
    }

    def mapped(name: str, which: str, parent: Any) -> None:
        correct = loaded[case["id"]]
        selected = loaded[which]
        source = selected["source"].to("cuda:0")
        control_proof: dict[str, Any] = {
            "control": "correct_source" if which == case["id"] else "wrong_source",
            "source_case_id": which,
            "recipient_case_id": case["id"],
        }
        if name == "physical_source_zero":
            source, zero_proof = controls.physical_zero(source, torch)
            control_proof.update(zero_proof)
        elif name == "within_bucket_wrong_source":
            source, resample_proof = controls.resample_wrong_source(
                source, int(correct["source"].shape[1]), torch
            )
            control_proof.update(resample_proof)
            control_proof["wrong_source_case_id"] = which
            control_proof["alignment_geometry_case_id"] = case["id"]
        plan = rendering.alignment_plan(
            correct["source_geometry"], rendered["geometry"], device="cuda:0"
        )
        predicted = mesh.map_content(parent, source, plan)
        mapped_cache = architectures.content_to_cache(predicted, runtime.model)
        logits = runtime_api.continuation_logits(runtime, rendered, mapped_cache, name)
        trace = list(runtime.trace)
        proof = scoring.validate_execution(
            runtime.trace,
            len(rendered["prefix_ids"]),
            rendered["continuation_ids"],
            execution_kind="cached_suffix",
            model_id="granite",
            purpose=name,
        )
        arms[name] = {
            "metrics": scoring.score_logits(
                native, logits, rendered["target_ids"], torch
            ),
            "source_case_id": which,
            "control_proof": control_proof,
            "suffix_trace": trace,
            "suffix_proof": proof,
        }
        del source, predicted, mapped_cache, logits

    mapped("mapped_correct_source", case["id"], adapter)
    mapped("physical_source_zero", case["id"], adapter)
    mapped("within_bucket_wrong_source", wrong_id, adapter)
    mapped("seeded_untrained", case["id"], untrained)
    del cached, cache
    return {
        "case_id": case["id"],
        "article_sha256": case["article_sha256"],
        "prefix_bucket": case["prefix_bucket"],
        "arms": arms,
        **FLAGS,
    }


def _evaluate(
    label: str,
    runtime: Any,
    adapter: Any,
    untrained: Any,
    config: Mapping[str, Any],
    payload: Mapping[str, Any],
    captures: Mapping[str, Any],
    loaded: Mapping[str, Mapping[str, Any]],
    native_refs: Mapping[str, Mapping[str, Any]],
    out: Path,
    mods: Mapping[str, Any],
    torch: Any,
) -> dict[str, Any]:
    indexed = {r["id"]: r for r in payload["cases"]}
    ids = payload["_fit_selection"]["fit_ids"]
    rows = []
    started = time.perf_counter()
    for i, case_id in enumerate(ids):
        rows.append(
            _measure(
                runtime,
                indexed[case_id],
                payload,
                captures,
                loaded,
                native_refs,
                adapter,
                untrained,
                ids[i ^ 1],
                config,
                mods,
                torch,
            )
        )
    path = out / f"{label}-measurements.jsonl"
    for row in rows:
        append(path, row)
    return {
        "label": label,
        "rows": FIT_CASES,
        "measurements": binding(path),
        "evaluation_seconds": time.perf_counter() - started,
        "mapped_kl": [
            float(r["arms"]["mapped_correct_source"]["metrics"]["kl_native_to_arm"])
            for r in rows
        ],
    }


def _train_one_update(
    record: Mapping[str, Any],
    case: Mapping[str, Any],
    saved: Mapping[str, Any],
    runtime: Any,
    adapter: Any,
    optimizer: Any,
    config: Mapping[str, Any],
    resources: Path,
    mods: Mapping[str, Any],
    torch: Any,
) -> Mapping[str, Any]:
    source = plan = None
    try:
        rendered = _render(runtime, case, mods["mesh_rendering"])
        source = saved["source"].to("cuda:0")
        plan = mods["mesh_rendering"].alignment_plan(
            saved["source_geometry"], rendered["geometry"], device="cuda:0"
        )
        measured = mods["train_core"].train_step(
            runtime, adapter, source, plan, rendered, optimizer, torch, "pure_kl"
        )
        append(
            resources,
            resource_row(
                config,
                mods["resource_guard"],
                torch,
                f"update-{record['step']}-before-barrier",
            ),
        )
        return measured
    finally:
        source = plan = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    payload = validate_config(config, config_path, claimed)
    if not output.is_dir() or any(output.iterdir()):
        raise FitProbeError("launcher must provide one empty run directory")
    run = output
    storage_plan = json.loads(check(config["storage_plan"]).read_text())
    free_disk = shutil.disk_usage(run).free
    projected = int(storage_plan["serialized_tensor_bytes_upper_estimate"])
    reserve = int(config["tensor_budget"]["disk_reserve_bytes"])
    if free_disk < projected + reserve:
        raise FitProbeError("projected tensors would consume the fixed disk reserve")
    write(
        run / "storage-admission.json",
        {
            "schema": "qwen-granite-adapter-fit-storage-admission/v1",
            "storage_plan": config["storage_plan"],
            "projected_tensor_bytes": projected,
            "free_bytes": free_disk,
            "reserve_bytes": reserve,
            "passed": True,
            **FLAGS,
        },
    )
    write(
        run / "RUN.json",
        {
            "schema": "qwen-granite-adapter-fit-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "gh200",
        },
    )
    paths = {name: check(record) for name, record in config["helpers"].items()}
    mods = {
        name: load_module(name, paths[name])
        for name in (
            "resource_guard",
            "mesh_architectures",
            "mesh_rendering",
            "continuation_scoring",
            "roster_runtime",
            "transfer_runtime",
            "mesh_adapter",
            "selected_layer_training",
            "objective_switch",
            "train_core",
            "transfer_controls",
        )
    }
    validate_layer_mapping(mods)
    guard = mods["resource_guard"]
    admission = guard.resources(dict(config), admission=True)
    write(
        run / "admission.json",
        {"schema": "qwen-granite-adapter-fit-admission/v1", **admission},
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise FitProbeError("CUDA environment controls changed")
    import torch
    import transformers  # pyright: ignore[reportMissingImports]

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / total, 0
    )
    write(
        run / "runtime-controls.json",
        {
            "schema": "qwen-granite-adapter-fit-runtime-controls/v1",
            "seed": config["seed"],
            "cuda_seeded": True,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "allocator_limit_bytes": config["cuda"]["allocator_limit_bytes"],
            "device_total_memory": total,
        },
    )
    manifest = json.loads(check(config["manifest"]).read_text())
    source_dir = run / "source"
    source_dir.mkdir()
    init_dir = run / "initialization"
    init_dir.mkdir()
    training = run / "training"
    training.mkdir()
    evaluation = run / "evaluation"
    evaluation.mkdir()
    resources = run / "resources.jsonl"
    captures = capture_sources(
        config, payload, manifest, source_dir, mods, torch, transformers, resources
    )
    loaded = {
        case_id: _load_capture(captures[case_id], torch)
        for case_id in payload["_fit_selection"]["ordered_union_ids"]
    }
    append(
        resources,
        resource_row(config, guard, torch, "source-clean"),
    )
    torch.cuda.reset_peak_memory_stats()
    runtime = None
    adapter = None
    untrained = None
    optimizer = None
    primary = None
    try:
        (
            runtime,
            adapter,
            untrained,
            init,
            untrained_meta,
            native_refs,
        ) = _adapter_and_initialization(
            config,
            payload,
            manifest,
            captures,
            loaded,
            init_dir,
            training,
            mods,
            torch,
            transformers,
        )
        model_before = _manifest(torch, mods["roster_runtime"], runtime.model)
        write(run / "model-before.json", model_before)
        append(resources, resource_row(config, guard, torch, "target-model-loaded"))
        start = _save_checkpoint(
            adapter, "initialized-start", 0, training, config, mods, torch
        )
        append(resources, resource_row(config, guard, torch, "initialized-start"))
        start_eval = _evaluate(
            "start",
            runtime,
            adapter,
            untrained,
            config,
            payload,
            captures,
            loaded,
            native_refs,
            evaluation,
            mods,
            torch,
        )
        optimizer = mods["train_core"].build_optimizer(adapter, torch)
        indexed = {r["id"]: r for r in payload["cases"]}
        updates = training / "updates.jsonl"
        training_started = time.perf_counter()
        for record in training_schedule(payload["_fit_selection"]["fit_ids"]):
            case = indexed[record["case_id"]]
            measured = _train_one_update(
                record,
                case,
                loaded[record["case_id"]],
                runtime,
                adapter,
                optimizer,
                config,
                resources,
                mods,
                torch,
            )
            append(updates, {**record, **measured, **FLAGS})
            if record["step"] == 1:
                write(
                    training / "optimizer-state-after-first-update.json",
                    optimizer_state_proof(optimizer, adapter, torch),
                )
        optimizer.zero_grad(set_to_none=True)
        optimizer = None
        training_seconds = time.perf_counter() - training_started
        adapter.eval().requires_grad_(False)
        end = _save_checkpoint(
            adapter, "fit-endpoint", 64, training, config, mods, torch
        )
        inventory = {
            "schema": "qwen-granite-adapter-fit-checkpoint-inventory/v1",
            "records": [
                {"label": "seeded_untrained", **untrained_meta},
                {"label": "initialized_start", **start},
                {"label": "fit_endpoint", **end},
            ],
        }
        inventory_binding = write(training / "checkpoint-inventory.json", inventory)
        write(
            training / "ENDPOINTS-FROZEN.json",
            {
                "schema": "qwen-granite-adapter-fit-endpoints-frozen/v1",
                "checkpoint_inventory": inventory_binding,
                "start_evaluation_observed": True,
                "endpoint_evaluation_observed": False,
                **FLAGS,
            },
        )
        end_eval = _evaluate(
            "end",
            runtime,
            adapter,
            untrained,
            config,
            payload,
            captures,
            loaded,
            native_refs,
            evaluation,
            mods,
            torch,
        )
        append(resources, resource_row(config, guard, torch, "evaluation-complete"))
        gate = fit_gate(start_eval["mapped_kl"], end_eval["mapped_kl"])
        tensor_records = [
            {
                "kind": "source_capture",
                "case_id": case_id,
                "file": captures[case_id]["file"],
            }
            for case_id in payload["_fit_selection"]["ordered_union_ids"]
        ]
        target_records = json.loads((init_dir / "target-captures.json").read_text())
        tensor_records.extend(
            {
                "kind": "target_capture",
                "case_id": case_id,
                "file": target_records[case_id]["file"],
            }
            for case_id in payload["_fit_selection"]["initialization_ids"]
        )
        tensor_records.extend(
            {
                "kind": "native_logits",
                "case_id": case_id,
                "file": native_refs[case_id]["file"],
            }
            for case_id in payload["_fit_selection"]["fit_ids"]
        )
        tensor_records.extend(
            {
                "kind": "adapter_checkpoint",
                "label": row["label"],
                "file": row["checkpoint"],
            }
            for row in inventory["records"]
        )
        tensor_bytes = sum(int(row["file"]["bytes"]) for row in tensor_records)
        if (
            tensor_bytes > config["tensor_budget"]["new_tensor_bytes_maximum"]
            or tensor_bytes
            > json.loads(check(config["storage_plan"]).read_text())[
                "serialized_tensor_bytes_upper_estimate"
            ]
        ):
            raise FitProbeError("new tensor inventory exceeded fixed 30 GiB budget")
        write(
            run / "tensor-inventory.json",
            {
                "schema": "qwen-granite-adapter-fit-tensor-inventory/v1",
                "records": tensor_records,
                "files": len(tensor_records),
                "bytes": tensor_bytes,
                "content_hashes_computed_once_at_finalization": True,
                **FLAGS,
            },
        )
        summary = {
            "schema": "qwen-granite-adapter-fit-training-summary/v1",
            "updates": 64,
            "epochs": 16,
            "fit_cases": 4,
            "objective": "pure_kl",
            "schedule_sha256": canonical(
                training_schedule(payload["_fit_selection"]["fit_ids"])
            ),
            "updates_file": binding(updates),
            "training_seconds": training_seconds,
            **FLAGS,
        }
        write(training / "summary.json", summary)
        model_after = _manifest(torch, mods["roster_runtime"], runtime.model)
        write(run / "model-after.json", model_after)
        if model_before != model_after:
            raise FitProbeError("Granite model changed during fit probe")
        append(
            resources,
            resource_row(config, guard, torch, "completed"),
        )
        adapter = None
        untrained = None
        loaded.clear()
        gc.collect()
        cleanup = _cleanup(torch, mods["roster_runtime"], runtime, run / "cleanup.json")
        runtime = None
        result = {
            "schema": RESULT_SCHEMA,
            "config_sha256": claimed,
            "source_captures": binding(source_dir / "captures.json"),
            "target_captures": binding(init_dir / "target-captures.json"),
            "native_logits": binding(init_dir / "native-logits.json"),
            "initialization": binding(init_dir / "report.json"),
            "checkpoint_inventory": binding(training / "checkpoint-inventory.json"),
            "endpoints_frozen": binding(training / "ENDPOINTS-FROZEN.json"),
            "optimizer_state_after_first_update": binding(
                training / "optimizer-state-after-first-update.json"
            ),
            "training_summary": binding(training / "summary.json"),
            "captures_frozen": binding(init_dir / "CAPTURES-FROZEN.json"),
            "tensor_inventory": binding(run / "tensor-inventory.json"),
            "admission": binding(run / "admission.json"),
            "storage_admission": binding(run / "storage-admission.json"),
            "runtime_controls": binding(run / "runtime-controls.json"),
            "resources": binding(resources),
            "model_before": binding(run / "model-before.json"),
            "model_after": binding(run / "model-after.json"),
            "cleanup": binding(run / "cleanup.json"),
            "strict_zero": cleanup["strict_zero"],
            "evaluations": {"start": start_eval, "end": end_eval},
            "fit_gate": gate,
            "model_frozen": True,
            "source_model_loaded_then_cleaned": True,
            "training_performed": True,
            "dev_evaluation_performed": False,
            **FLAGS,
        }
        result_binding = write(run / "result.json", result)
        write(
            run / "WORK-COMPLETE.json",
            {
                "schema": "qwen-granite-adapter-fit-work-complete/v1",
                "pid": os.getpid(),
                "completed_unix": time.time(),
                "config_sha256": claimed,
                "result": result_binding,
                "flags": FLAGS,
            },
        )
        return result
    except BaseException as error:
        primary = error
        write(
            run / "primary-error.json",
            {
                "error_type": type(error).__name__,
                "error_message": str(error),
                "traceback": traceback.format_exc(),
                **FLAGS,
            },
        )
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        if runtime is not None:
            try:
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                optimizer = None
                for value in (adapter, untrained):
                    if value is not None:
                        value.to("cpu")
                adapter = untrained = None
                loaded.clear()
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                _cleanup(torch, mods["roster_runtime"], runtime, run / "cleanup.json")
            except BaseException as cleanup_error:
                if not (run / "cleanup-error.json").exists():
                    write(
                        run / "cleanup-error.json",
                        {
                            "error_type": type(cleanup_error).__name__,
                            "error_message": str(cleanup_error),
                            **FLAGS,
                        },
                    )
                if primary is None:
                    raise


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--config-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--validate-only", action="store_true")
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    payload = validate_config(config, a.config, a.config_sha256)
    if a.validate_only:
        paths = {name: check(record) for name, record in config["helpers"].items()}
        imported = []
        mods = {}
        for name in (
            "resource_guard",
            "mesh_architectures",
            "mesh_rendering",
            "continuation_scoring",
            "roster_runtime",
            "transfer_runtime",
            "mesh_adapter",
            "selected_layer_training",
            "objective_switch",
            "train_core",
            "transfer_controls",
        ):
            mods[name] = load_module(name, paths[name])
            imported.append(name)
        validate_layer_mapping(mods)
        import torch

        if torch.cuda.is_initialized():
            raise FitProbeError("CPU validation initialized CUDA")
        print(
            json.dumps(
                {
                    "cpu_validation_passed": True,
                    "gpu_started": False,
                    "config_sha256": a.config_sha256,
                    "cases": len(payload["cases"]),
                    "imported_helpers": sorted(imported),
                    "torch_imported": True,
                    "cuda_initialized": False,
                }
            )
        )
        return
    signal.signal(
        signal.SIGALRM,
        lambda *_: (_ for _ in ()).throw(TimeoutError("fit probe deadline exceeded")),
    )
    signal.alarm(INNER_TIMEOUT)
    try:
        execute(a.config, a.config_sha256, a.output)
    except BaseException as e:
        run = a.output
        run.mkdir(parents=True, exist_ok=True)
        if not (run / "FAILED.json").exists():
            write(
                run / "FAILED.json",
                {
                    "schema": "qwen-granite-adapter-fit-failed/v1",
                    "pid": os.getpid(),
                    "failed_unix": time.time(),
                    "config_sha256": a.config_sha256,
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                    "flags": FLAGS,
                },
            )
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
