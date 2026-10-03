#!/usr/bin/env python3
"""CUDA FP32 execution boundary for the 64-update training pilot.

This module does not select or qualify a checkpoint.  It runs the unchanged
campaign training loop as a fresh-AdamW warm start from step 4608 while making
the already-reviewed FP16-coefficient/FP32-execution contract observable.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Iterator, Mapping, Sequence, cast


SCHEMA = "cuda-training-pilot-runtime/v2"
SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
TARGET_IDENTITY = "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77"
EXPECTED_UPDATES = 64
EXPECTED_MSE_WEIGHT = 0.02
EXPECTED_QUERIES = 8
EXPECTED_QUERY_OBJECTIVE = {
    "schema": "mesh-equal-query-mean/v1",
    "queries_per_prefix": EXPECTED_QUERIES,
    "query_reduction": "equal_query_mean",
    "prefix_mse_applications_per_step": 1,
    "mapped_graph_recomputed_per_query": True,
    "online_teacher_recomputed_per_query": True,
}


class PilotRuntimeError(RuntimeError):
    """Fail-closed pilot execution or evidence error."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_new(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x") as stream:
        json.dump(dict(value), stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _floating_tensors(module: Any) -> list[Any]:
    return [value for value in module.state_dict().values() if value.is_floating_point()]


def _require_module_domain(
    torch: Any,
    module: Any,
    *,
    dtype: Any,
    device_type: str,
    frozen: bool | None,
    label: str,
) -> None:
    tensors = _floating_tensors(module)
    if not tensors or any(
        value.dtype != dtype
        or value.device.type != device_type
        or not bool(torch.isfinite(value).all())
        for value in tensors
    ):
        raise PilotRuntimeError(f"{label} floating dtype/device/finite contract changed")
    if frozen is not None and any(
        parameter.requires_grad is not (not frozen) for parameter in module.parameters()
    ):
        raise PilotRuntimeError(f"{label} gradient ownership changed")


def _cache_pairs(cache: Any) -> tuple[tuple[Any, Any], ...]:
    if cache is None:
        return ()
    if hasattr(cache, "to_legacy_cache"):
        raw = cache.to_legacy_cache()
    elif hasattr(cache, "layers"):
        raw = tuple((layer.keys, layer.values) for layer in cache.layers)
    else:
        raw = tuple(cache)
    pairs = tuple((item[0], item[1]) for item in raw)
    if not pairs:
        raise PilotRuntimeError("observed cache is empty")
    return pairs


def _validate_cache_domain(
    torch: Any, cache: Any, *, dtype: Any, device_type: str
) -> tuple[int, dict[str, Any]]:
    pairs = _cache_pairs(cache)
    if not pairs:
        return 0, {
            "all_connected": False,
            "connected_tensors": 0,
            "total_tensors": 0,
            "layers": [],
        }
    lengths: set[int] = set()
    layers: list[dict[str, Any]] = []
    connected = 0
    for layer, (key, value) in enumerate(pairs):
        if (
            not isinstance(key, torch.Tensor)
            or not isinstance(value, torch.Tensor)
            or key.dtype != dtype
            or value.dtype != dtype
            or key.device.type != device_type
            or value.device.type != device_type
            or key.shape != value.shape
            or key.ndim != 4
            or not bool(torch.isfinite(key).all())
            or not bool(torch.isfinite(value).all())
        ):
            raise PilotRuntimeError("observed cache dtype/device/shape/finite contract changed")
        lengths.add(int(key.shape[-2]))
        key_connected = bool(key.requires_grad)
        value_connected = bool(value.requires_grad)
        connected += int(key_connected) + int(value_connected)
        layers.append({
            "layer": layer,
            "key_requires_grad": key_connected,
            "value_requires_grad": value_connected,
        })
    if len(lengths) != 1:
        raise PilotRuntimeError("observed cache layers disagree on token length")
    total = 2 * len(pairs)
    return lengths.pop(), {
        "all_connected": connected == total,
        "connected_tensors": connected,
        "total_tensors": total,
        "layers": layers,
    }


def _install_forward_audit(
    torch: Any,
    runtime: Any,
    audit: dict[str, Any],
    *,
    device_type: str = "cuda",
) -> tuple[Any, Any]:
    pending: list[dict[str, Any]] = []

    def before(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        if not isinstance(ids, torch.Tensor):
            raise PilotRuntimeError("observed input IDs changed dtype/device/shape")
        ids_tensor = cast(Any, ids)
        if (
            ids_tensor.dtype != torch.long
            or ids_tensor.device.type != device_type
            or ids_tensor.ndim != 2
        ):
            raise PilotRuntimeError("observed input IDs changed dtype/device/shape")
        cache = kwargs.get("past_key_values")
        length, connectivity = _validate_cache_domain(
            torch, cache, dtype=torch.float32, device_type=device_type
        )
        grad_enabled = bool(torch.is_grad_enabled())
        if cache is not None and grad_enabled and not connectivity["all_connected"]:
            raise PilotRuntimeError(
                "training cache has a detached K/V tensor in the adapter graph"
            )
        record = {
            "input_tokens": int(ids_tensor.shape[-1]),
            "cache_present": cache is not None,
            "cache_length": length,
            "grad_enabled": grad_enabled,
            "cache_requires_grad": connectivity["all_connected"],
            "cache_connected_tensors": connectivity["connected_tensors"],
            "cache_total_tensors": connectivity["total_tensors"],
            "cache_gradient_connectivity": connectivity["layers"],
            "purpose": getattr(runtime, "_forward_purpose", None),
        }
        pending.append(record)
        audit["forward_calls"] += 1
        if record["purpose"] == "training_supervision":
            audit["teacher_training_calls"] += 1
        elif cache is not None and grad_enabled:
            audit["mapped_training_calls"] += 1
        elif cache is not None:
            audit["mapped_evaluation_calls"] += 1
        else:
            audit["native_evaluation_calls"] += 1
        if cache is not None and grad_enabled:
            audit["cached_gradient_calls"] += 1
            audit["cache_connected_tensors"] += connectivity["connected_tensors"]
            audit["cache_total_tensors"] += connectivity["total_tensors"]
        elif cache is not None:
            audit["cached_evaluation_calls"] += 1
        else:
            audit["uncached_calls"] += 1
        audit["maximum_cache_tokens"] = max(audit["maximum_cache_tokens"], length)

    def after(
        _module: Any,
        _args: tuple[Any, ...],
        _kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        if not pending:
            raise PilotRuntimeError("forward audit post-hook has no matching pre-hook")
        logits = output.get("logits") if isinstance(output, Mapping) else getattr(output, "logits", None)
        if not isinstance(logits, torch.Tensor):
            raise PilotRuntimeError("observed logits dtype/device/finite contract changed")
        logits_tensor = cast(Any, logits)
        if (
            logits_tensor.dtype != torch.float32
            or logits_tensor.device.type != device_type
            or not bool(torch.isfinite(logits_tensor).all())
        ):
            raise PilotRuntimeError("observed logits dtype/device/finite contract changed")
        record = pending.pop(0)
        if (
            record["cache_present"]
            and record["grad_enabled"]
            and not logits_tensor.requires_grad
        ):
            raise PilotRuntimeError("cached training logits are detached from the adapter graph")
        returned = output.get("past_key_values") if isinstance(output, Mapping) else getattr(output, "past_key_values", None)
        if returned is not None:
            _validate_cache_domain(
                torch, returned, dtype=torch.float32, device_type=device_type
            )
        if len(audit["samples"]) < 16:
            audit["samples"].append(
                {
                    **record,
                    "logits_shape": list(logits_tensor.shape),
                    "logits_requires_grad": logits_tensor.requires_grad,
                }
            )

    return (
        runtime.model.register_forward_pre_hook(before, with_kwargs=True),
        runtime.model.register_forward_hook(after, with_kwargs=True),
    )


def _source_capture_record(path: Path, *, expected_identity: str) -> dict[str, Any]:
    config_path = path / "config.json"
    done_path = path / "DONE.json"
    if not config_path.is_file() or not done_path.is_file():
        raise PilotRuntimeError("source capture is incomplete")
    config = json.loads(config_path.read_text())
    arguments = config.get("arguments")
    models = config.get("models")
    if (
        not isinstance(arguments, Mapping)
        or arguments.get("mode") != "capture"
        or arguments.get("model") != "qwen3"
        or arguments.get("dtype") != "float16"
        or not isinstance(models, Mapping)
        or models.get("qwen3", {}).get("identity") != expected_identity
    ):
        raise PilotRuntimeError("source capture is not the frozen Qwen FP16 capture")
    return {
        "path": str(path.resolve()),
        "config_sha256": _file_sha256(config_path),
        "done_sha256": _file_sha256(done_path),
        "identity": expected_identity,
        "execution_dtype": "float16",
    }


def validate_pilot_arguments(
    plan: Mapping[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    pilot = plan.get("pilot")
    if not isinstance(pilot, Mapping):
        raise PilotRuntimeError("pilot plan block is missing")
    development_ids = pilot.get("development_case_ids")
    if (
        pilot.get("updates") != EXPECTED_UPDATES
        or pilot.get("mse_weight") != EXPECTED_MSE_WEIGHT
        or pilot.get("queries_per_prefix") != EXPECTED_QUERIES
        or pilot.get("training_case_count") != 1536
        or pilot.get("development_subset") != {"exact_per_category": 1, "natural": 4}
        or pilot.get("quality_certified") is not False
        or pilot.get("promotion_allowed") is not False
        or not isinstance(development_ids, list)
        or len(development_ids) != 8
        or len(set(development_ids)) != 8
        or any(not isinstance(value, str) or not value for value in development_ids)
    ):
        raise PilotRuntimeError("pilot inventory or claim contract changed")
    expected = {
        "device": "cuda:0",
        "dtype": "float32",
        "attention": "eager",
        "source": "qwen3",
        "target": "phi3",
        "target_supervision": "online",
        "adapter_kind": "position",
        "rank": 256,
        "residual_rank": 64,
        "mixer_only_steps": 0,
        "max_new_tokens": 8,
        "steps": EXPECTED_UPDATES,
        "eval_every": EXPECTED_UPDATES,
        "queries_per_prefix": EXPECTED_QUERIES,
        "mse_weight": EXPECTED_MSE_WEIGHT,
        "kl_weight": 1.0,
        "lr": 3e-5,
        "seed": 20260926,
        "alignment_backend": "reference",
    }
    for name, value in expected.items():
        if getattr(args, name, None) != value:
            raise PilotRuntimeError(f"pilot argument changed: {name}")
    if bool(getattr(args, "switch_target_supervision", False)):
        raise PilotRuntimeError("online warm start must not request supervision migration")
    if bool(getattr(args, "upgrade_v1", False)) or bool(getattr(args, "upgrade_v2", False)):
        raise PilotRuntimeError("pilot cannot upgrade the adapter architecture")
    checkpoint = Path(args.checkpoint)
    binding = plan.get("bindings", {}).get("checkpoint")
    if (
        not checkpoint.is_file()
        or not isinstance(binding, Mapping)
        or str(checkpoint.resolve()) != str(Path(str(binding.get("path"))).resolve())
        or _file_sha256(checkpoint) != binding.get("sha256")
    ):
        raise PilotRuntimeError("step-4608 checkpoint binding changed")
    captures = {
        "train": _source_capture_record(
            Path(args.source_capture), expected_identity=SOURCE_IDENTITY
        ),
        "development": _source_capture_record(
            Path(args.dev_source_capture), expected_identity=SOURCE_IDENTITY
        ),
    }
    return {
        "arguments": expected,
        "source_captures": captures,
        "development_case_ids": list(development_ids),
    }


def _load_schedule_contract(plan: Mapping[str, Any]) -> tuple[dict[str, Any], Any]:
    record = plan.get("schedule_contract")
    if not isinstance(record, Mapping) or set(record) != {"path", "sha256", "bytes"}:
        raise PilotRuntimeError("schedule contract binding is invalid")
    path = Path(str(record["path"]))
    if (
        not path.is_file()
        or path.stat().st_size != record["bytes"]
        or _file_sha256(path) != record["sha256"]
    ):
        raise PilotRuntimeError("schedule contract changed")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise PilotRuntimeError("schedule contract must be an object")
    helper_record = plan.get("bindings", {}).get("schedule_helper")
    if (
        not isinstance(helper_record, Mapping)
        or set(helper_record) != {"path", "sha256", "bytes"}
    ):
        raise PilotRuntimeError("schedule helper binding is invalid")
    helper_path = Path(str(helper_record["path"]))
    if (
        not helper_path.is_file()
        or helper_path.stat().st_size != helper_record["bytes"]
        or _file_sha256(helper_path) != helper_record["sha256"]
    ):
        raise PilotRuntimeError("schedule helper changed")
    module_name = "_cuda_training_pilot_schedule_contract"
    if module_name in sys.modules:
        raise PilotRuntimeError("schedule helper canonical name is already occupied")
    spec = importlib.util.spec_from_file_location(module_name, helper_path)
    if spec is None or spec.loader is None:
        raise PilotRuntimeError("schedule helper cannot be imported")
    helper = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = helper
    try:
        spec.loader.exec_module(helper)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    sys.modules.pop(module_name, None)
    if not callable(getattr(helper, "validate_observed", None)):
        raise PilotRuntimeError("schedule helper validator is missing")
    evaluation = value.get("evaluation_inventory")
    expected_evaluation_sha = getattr(helper, "EXPECTED_EVALUATION_SHA256", None)
    evaluation_ids = (
        [record.get("case_id") for record in evaluation]
        if isinstance(evaluation, list)
        and all(isinstance(record, Mapping) for record in evaluation)
        else None
    )
    if (
        evaluation_ids != plan.get("pilot", {}).get("development_case_ids")
        or value.get("evaluation_inventory_sha256") != _canonical_sha256(evaluation)
        or value.get("evaluation_inventory_sha256") != expected_evaluation_sha
    ):
        raise PilotRuntimeError("fixed pilot development inventory changed")
    return value, helper


def _observed_query_record(
    campaign: Any,
    case: Mapping[str, Any],
    visit: int,
    count: int,
    views: Sequence[Mapping[str, Any]],
    *,
    step: int,
) -> dict[str, Any]:
    category = "natural" if "continuation" in case else case.get("category")
    return {
        "step": step,
        "case_id": case["id"],
        "category": category,
        "visit": visit,
        "requested_count": count,
        "actual_query_count": len(views),
        "query_keys": [view.get("training_query_key") for view in views],
        "views": [
            {
                "training_query_key": view.get("training_query_key"),
                "question_sha256": campaign.digest(view.get("question")),
                "answer_sha256": campaign.digest(view.get("answer")),
                "continuation_sha256": campaign.digest(view.get("continuation")),
            }
            for view in views
        ],
    }


@contextmanager
def _training_hooks(
    plan: Mapping[str, Any],
    campaign: Any,
    device_module: Any,
    output: Path,
    audit: dict[str, Any],
) -> Iterator[None]:
    import torch

    original_loader = campaign.AutoModelForCausalLM
    original_runtime = campaign.ModelRuntime
    original_adapter_loader = campaign.load_adapter
    original_queries = campaign.training_queries
    original_evaluate = campaign.evaluate_adapter
    original_emit = campaign.emit
    runtimes: list[Any] = []
    handles: list[Any] = []
    checkpoint_manifest: dict[str, Any] | None = None

    class RecipientLoader:
        @staticmethod
        def from_pretrained(path: Any, **kwargs: Any) -> Any:
            if (
                kwargs.get("dtype") != torch.float32
                or kwargs.get("attn_implementation") != "eager"
                or kwargs.get("use_safetensors") is not True
            ):
                raise PilotRuntimeError("campaign requested unexpected Phi load settings")
            kwargs["dtype"] = torch.float16
            kwargs["local_files_only"] = True
            model = original_loader.from_pretrained(path, **kwargs)
            _require_module_domain(
                torch, model, dtype=torch.float16, device_type="cpu", frozen=None,
                label="Phi checkpoint basis",
            )
            before = device_module.parameter_manifest(torch, model)
            model.float()
            _require_module_domain(
                torch, model, dtype=torch.float32, device_type="cpu", frozen=None,
                label="Phi coefficient upcast",
            )
            after = device_module.parameter_manifest(torch, model)
            if before != after:
                raise PilotRuntimeError("FP16-valued Phi coefficients changed during FP32 upcast")
            audit["coefficient_manifest"] = before
            return model

    def audited_runtime(*args: Any, **kwargs: Any) -> Any:
        runtime = original_runtime(*args, **kwargs)
        if runtime.identity != TARGET_IDENTITY:
            raise PilotRuntimeError("pilot loaded an unexpected target identity")
        _require_module_domain(
            torch, runtime.model, dtype=torch.float32, device_type="cuda", frozen=True,
            label="Phi runtime",
        )
        audit["target_manifest"] = device_module.parameter_manifest(
            torch, runtime.model
        )
        current = _install_forward_audit(torch, runtime, audit)
        handles.extend(current)
        runtimes.append(runtime)
        device_module.record_memory(
            plan, output, "training", "model_loaded", runtime.device,
            model=runtime.identity,
        )
        return runtime

    def audited_adapter(*args: Any, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        nonlocal checkpoint_manifest
        adapter, saved = original_adapter_loader(*args, **kwargs)
        if (
            saved.get("schema") != "mesh-directed-adapter/v2"
            or saved.get("step") != 4608
            or saved.get("quality_certified") is not False
            or any("optim" in key.lower() for key in saved)
        ):
            raise PilotRuntimeError("warm-start checkpoint metadata changed")
        _require_module_domain(
            torch, adapter, dtype=torch.float32, device_type="cuda", frozen=False,
            label="step-4608 adapter",
        )
        current_manifest = device_module.parameter_manifest(torch, adapter)
        checkpoint_manifest = current_manifest
        audit["adapter_manifest"] = current_manifest
        audit["optimizer_resume"] = False
        audit["optimizer_initialization"] = "fresh AdamW from identical step-4608 adapter"
        if not runtimes:
            raise PilotRuntimeError("adapter loaded before the target runtime")
        device_module.record_memory(
            plan,
            output,
            "training",
            "parent_adapter_loaded",
            runtimes[0].device,
            adapter_tensors=current_manifest["tensor_count"],
        )
        return adapter, saved

    def audited_queries(case: dict[str, Any], visit: int, count: int) -> list[dict[str, Any]]:
        views = original_queries(case, visit, count)
        record = _observed_query_record(
            campaign,
            case,
            visit,
            count,
            views,
            step=len(audit["observed_schedule"]) + 1,
        )
        audit["observed_schedule"].append(record)
        return views

    def pilot_evaluate(
        runtime: Any,
        source_runtime: Any,
        adapter: Any,
        cases: list[dict[str, Any]],
        output_path: Path,
        **kwargs: Any,
    ) -> dict[str, Any]:
        development_ids = list(plan["pilot"]["development_case_ids"])
        indexed = {str(case["id"]): case for case in cases}
        if len(indexed) != len(cases) or not set(development_ids).issubset(indexed):
            raise PilotRuntimeError("fixed pilot development subset is unavailable")
        subset = [indexed[case_id] for case_id in development_ids]
        exact_categories = sorted(
            str(case["category"]) for case in subset if "continuation" not in case
        )
        natural_count = sum("continuation" in case for case in subset)
        if exact_categories != ["comparison", "lookup", "prose", "relation"] or natural_count != 4:
            raise PilotRuntimeError("fixed pilot development subset shape changed")
        result = original_evaluate(
            runtime, source_runtime, adapter, subset, output_path, **kwargs
        )
        result = dict(result)
        result.update(
            pilot_subset_only=True,
            pilot_development_case_ids=development_ids,
            quality_certified=False,
            promotion_allowed=False,
        )
        audit["development_evaluations"] += 1
        return result

    def audited_emit(event: str, **values: Any) -> None:
        original_emit(event, **values)
        if event == "train":
            if not runtimes or not isinstance(values.get("step"), int):
                raise PilotRuntimeError("training memory event lacks runtime or step")
            device_module.record_memory(
                plan,
                output,
                "training",
                f"update_{values['step']:05d}",
                runtimes[0].device,
                loss=values.get("loss"),
                grad_norm=values.get("grad_norm"),
            )
            audit["update_memory_events"] += 1

    campaign.AutoModelForCausalLM = RecipientLoader
    campaign.ModelRuntime = audited_runtime
    campaign.load_adapter = audited_adapter
    campaign.training_queries = audited_queries
    campaign.evaluate_adapter = pilot_evaluate
    campaign.emit = audited_emit
    try:
        yield
        if checkpoint_manifest is None:
            raise PilotRuntimeError("campaign never loaded the warm-start adapter")
        if len(runtimes) != 1:
            raise PilotRuntimeError("pilot constructed an unexpected runtime inventory")
        if any(parameter.grad is not None for parameter in runtimes[0].model.parameters()):
            raise PilotRuntimeError("frozen Phi parameters unexpectedly accumulated gradients")
        final_target_manifest = device_module.parameter_manifest(
            torch, runtimes[0].model
        )
        if final_target_manifest != audit["target_manifest"]:
            raise PilotRuntimeError("frozen Phi parameters changed during the pilot")
        device_module.record_memory(
            plan,
            output,
            "training",
            "training_complete",
            runtimes[0].device,
            forward_calls=audit["forward_calls"],
            updates=len(audit["observed_schedule"]),
        )
    finally:
        campaign.emit = original_emit
        campaign.evaluate_adapter = original_evaluate
        campaign.training_queries = original_queries
        campaign.load_adapter = original_adapter_loader
        campaign.ModelRuntime = original_runtime
        campaign.AutoModelForCausalLM = original_loader
        for handle in handles:
            handle.remove()
        runtimes.clear()
        gc.collect()


def _validate_training_rows(path: Path, observed_schedule: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not path.is_file():
        raise PilotRuntimeError("campaign training rows are missing")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != EXPECTED_UPDATES or len(observed_schedule) != EXPECTED_UPDATES:
        raise PilotRuntimeError("pilot did not complete exactly 64 updates")
    for index, (row, schedule) in enumerate(zip(rows, observed_schedule, strict=True), 1):
        if (
            row.get("step") != index
            or row.get("case_id") != schedule["case_id"]
            or row.get("task") != schedule["category"]
            or row.get("query_count") != schedule["actual_query_count"]
            or row.get("training_query_keys") != schedule["query_keys"]
        ):
            raise PilotRuntimeError("training row differs from observed deterministic schedule")
        for key in ("loss", "ce", "kl", "mse", "grad_norm", "step_seconds"):
            value = row.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise PilotRuntimeError(f"training row has invalid {key}")
        if row["grad_norm"] <= 0:
            raise PilotRuntimeError("training update has a nonpositive gradient norm")
        traces = [item.get("mapped_forward_trace") for item in row.get("query_metrics", [])]
        if len(traces) != row["query_count"] or any(
            not isinstance(trace, Mapping)
            or trace.get("cache_present") is not True
            or trace.get("prefix_tokens_forwarded") != 0
            or trace.get("used_native_prefix") is not False
            or trace.get("generated_native_prefix") is not False
            for trace in traces
        ):
            raise PilotRuntimeError("training row lost suffix-only source-cache evidence")
    return {
        "path": str(path.resolve()),
        "sha256": _file_sha256(path),
        "bytes": path.stat().st_size,
        "rows": len(rows),
        "loss_first": rows[0]["loss"],
        "loss_last": rows[-1]["loss"],
        "grad_norm_min": min(row["grad_norm"] for row in rows),
        "grad_norm_max": max(row["grad_norm"] for row in rows),
    }


def _validate_checkpoint(
    campaign: Any,
    path: Path,
    device_module: Any,
    *,
    expected_step: int,
    parent_sha256: str,
) -> dict[str, Any]:
    import torch

    if not path.is_file():
        raise PilotRuntimeError("pilot checkpoint is missing")
    adapter, saved = campaign.load_adapter(
        path,
        "cpu",
        source_identity=SOURCE_IDENTITY,
        target_identity=TARGET_IDENTITY,
    )
    provenance = saved.get("provenance")
    training_schedule = (
        provenance.get("training_schedule")
        if isinstance(provenance, Mapping)
        else None
    )
    if (
        saved.get("schema") != "mesh-directed-adapter/v2"
        or saved.get("step") != expected_step
        or saved.get("quality_certified") is not False
        or not isinstance(provenance, Mapping)
        or provenance.get("source_identity") != SOURCE_IDENTITY
        or provenance.get("target_identity") != TARGET_IDENTITY
        or provenance.get("parent_checkpoint_sha256") != parent_sha256
        or not isinstance(training_schedule, Mapping)
        or training_schedule.get("query_objective")
        != EXPECTED_QUERY_OBJECTIVE
        or provenance.get("target_supervision")
        != {
            "mode": "online",
            "dtype": "float32",
            "attention": "eager",
            "quantization": "model_dtype_then_float32",
        }
    ):
        raise PilotRuntimeError("pilot checkpoint metadata changed")
    _require_module_domain(
        torch, adapter, dtype=torch.float32, device_type="cpu", frozen=False,
        label=f"reloaded pilot step-{expected_step} adapter",
    )
    manifest = device_module.parameter_manifest(torch, adapter)
    del adapter, saved
    return {
        "path": str(path.resolve()),
        "sha256": _file_sha256(path),
        "bytes": path.stat().st_size,
        "step": expected_step,
        "state_manifest": manifest,
        "parent_checkpoint_sha256": parent_sha256,
        "query_objective": dict(EXPECTED_QUERY_OBJECTIVE),
        "mse_weight": EXPECTED_MSE_WEIGHT,
    }


def _validate_smoke_evaluation(
    output: Path, *, step: int, expected_case_ids: Sequence[str]
) -> dict[str, Any]:
    rows_path = output / f"dev-step-{step:05d}.jsonl"
    summary_path = output / f"dev-step-{step:05d}-summary.json"
    if not rows_path.is_file() or not summary_path.is_file():
        raise PilotRuntimeError("pilot smoke evaluation is incomplete")
    try:
        rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
        summary = json.loads(summary_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise PilotRuntimeError("pilot smoke evaluation is unreadable") from error
    case_ids = [row.get("case_id") for row in rows if isinstance(row, Mapping)]
    if (
        len(rows) != len(expected_case_ids)
        or len(case_ids) != len(rows)
        or case_ids != list(expected_case_ids)
        or len(set(case_ids)) != len(case_ids)
        or not isinstance(summary, Mapping)
    ):
        raise PilotRuntimeError("pilot smoke evaluation inventory changed")
    return {
        "step": step,
        "case_ids": case_ids,
        "rows": {
            "path": str(rows_path.resolve()),
            "sha256": _file_sha256(rows_path),
            "bytes": rows_path.stat().st_size,
            "count": len(rows),
        },
        "summary": {
            "path": str(summary_path.resolve()),
            "sha256": _file_sha256(summary_path),
            "bytes": summary_path.stat().st_size,
        },
        "subset_only": True,
        "development_screen": False,
        "qualification_allowed": False,
    }


def run_pilot(
    output: Path,
    plan: Mapping[str, Any],
    campaign: Any,
    device_module: Any,
    manifest: dict[str, Any],
    cases: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run and verify one non-scientific 64-update CUDA execution pilot."""

    import torch

    output = Path(output)
    if not output.is_dir():
        raise PilotRuntimeError("pilot output root must already exist")
    training_output = output / "training"
    if training_output.exists():
        raise PilotRuntimeError("pilot training output already exists")
    contract = validate_pilot_arguments(plan, args)
    runtime_manifest = device_module._validate_runtime_views(plan)[1]
    if manifest != runtime_manifest:
        raise PilotRuntimeError("active training manifest differs from reviewed runtime view")
    storage_evidence = {
        alias: device_module._checkpoint_storage_evidence(runtime_manifest, alias)
        for alias in ("qwen3", "phi3")
    }
    if not cases or Path(args.cases).is_file() is False:
        raise PilotRuntimeError("pilot training cases are missing")
    if json.loads(Path(args.cases).read_text()) != cases:
        raise PilotRuntimeError("active cases differ from the bound case file")
    schedule_contract, schedule_helper = _load_schedule_contract(plan)
    checkpoint_payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if any("optim" in key.lower() for key in checkpoint_payload):
        raise PilotRuntimeError("pilot unexpectedly found resumable optimizer state")
    del checkpoint_payload

    local_args = copy.copy(args)
    local_args.output = training_output
    training_output.mkdir(parents=False, exist_ok=False)
    audit: dict[str, Any] = {
        "forward_calls": 0,
        "cached_gradient_calls": 0,
        "cache_connected_tensors": 0,
        "cache_total_tensors": 0,
        "cached_evaluation_calls": 0,
        "uncached_calls": 0,
        "teacher_training_calls": 0,
        "mapped_training_calls": 0,
        "mapped_evaluation_calls": 0,
        "native_evaluation_calls": 0,
        "development_evaluations": 0,
        "update_memory_events": 0,
        "maximum_cache_tokens": 0,
        "samples": [],
        "observed_schedule": [],
    }
    try:
        with _training_hooks(plan, campaign, device_module, output, audit):
            campaign.train_adapter(local_args, manifest, cases)
        if (audit["cached_gradient_calls"] <= 0
                or audit["cache_total_tensors"] <= 0
                or audit["cache_connected_tensors"] != audit["cache_total_tensors"]):
            raise PilotRuntimeError(
                "pilot observed incomplete mapped-cache K/V gradient connectivity"
            )
        if audit["development_evaluations"] != 2:
            raise PilotRuntimeError("pilot must run only initial and endpoint subset evaluations")
        if audit["update_memory_events"] != EXPECTED_UPDATES:
            raise PilotRuntimeError("pilot is missing per-update memory evidence")
        schedule_sha = _canonical_sha256(audit["observed_schedule"])
        try:
            schedule_helper.validate_observed(
                schedule_contract, audit["observed_schedule"]
            )
        except Exception as error:
            raise PilotRuntimeError(
                "observed training schedule differs from frozen contract"
            ) from error
        expected_objectives = schedule_contract.get("query_objectives")
        observed_objectives = sum(
            int(record["actual_query_count"])
            for record in audit["observed_schedule"]
        )
        if (
            expected_objectives != observed_objectives
            or audit["teacher_training_calls"] != observed_objectives
            or audit["mapped_training_calls"] != observed_objectives
        ):
            raise PilotRuntimeError(
                "teacher or mapped call count differs from the frozen query inventory"
            )
        rows = _validate_training_rows(
            training_output / "training.jsonl", audit["observed_schedule"]
        )
        parent_sha256 = str(plan["bindings"]["checkpoint"]["sha256"])
        initial = _validate_checkpoint(
            campaign,
            training_output / "initial.pt",
            device_module,
            expected_step=0,
            parent_sha256=parent_sha256,
        )
        endpoint = _validate_checkpoint(
            campaign,
            training_output / f"step-{EXPECTED_UPDATES:05d}.pt",
            device_module,
            expected_step=EXPECTED_UPDATES,
            parent_sha256=parent_sha256,
        )
        if initial["state_manifest"] != audit["adapter_manifest"]:
            raise PilotRuntimeError(
                "pilot initial checkpoint differs from the loaded parent adapter"
            )
        if endpoint["state_manifest"] == initial["state_manifest"]:
            raise PilotRuntimeError("pilot endpoint adapter did not change")
        smoke = [
            _validate_smoke_evaluation(
                training_output,
                step=step,
                expected_case_ids=contract["development_case_ids"],
            )
            for step in (0, EXPECTED_UPDATES)
        ]
        evidence = {
            "schema": SCHEMA,
            "execution_only": True,
            "scientific_ablation": False,
            "optimizer_resume": False,
            "optimizer_initialization": audit["optimizer_initialization"],
            "warm_start_step": 4608,
            "updates": EXPECTED_UPDATES,
            "mse_weight": EXPECTED_MSE_WEIGHT,
            "coefficient_basis_dtype": "float16",
            "execution_dtype": "float32",
            "adapter_dtype": "float32",
            "checkpoint_storage": storage_evidence,
            "arguments": contract,
            "coefficient_manifest": audit["coefficient_manifest"],
            "initial_adapter_manifest": audit["adapter_manifest"],
            "forward_domain": {
                key: audit[key]
                for key in (
                    "forward_calls", "cached_gradient_calls", "cached_evaluation_calls",
                    "cache_connected_tensors", "cache_total_tensors",
                    "uncached_calls", "teacher_training_calls", "mapped_training_calls",
                    "mapped_evaluation_calls", "native_evaluation_calls",
                    "maximum_cache_tokens", "samples",
                )
            },
            "development_evaluations": audit["development_evaluations"],
            "update_memory_events": audit["update_memory_events"],
            "best_checkpoint_usable": False,
            "observed_schedule": audit["observed_schedule"],
            "observed_schedule_sha256": schedule_sha,
            "query_objectives": observed_objectives,
            "schedule_contract_sha256": schedule_contract["contract_sha256"],
            "training_rows": rows,
            "initial_checkpoint": initial,
            "endpoint_checkpoint": endpoint,
            "smoke_evaluations": smoke,
            "quality_certified": False,
            "promotion_allowed": False,
            "training_ablation_allowed": False,
        }
        _write_new(output / "pilot-runtime-evidence.json", evidence)
        gc.collect()
        cleanup = device_module.cleanup(plan, output, "training", final=True)
        return {
            "schema": SCHEMA + "/result",
            "evidence": str((output / "pilot-runtime-evidence.json").resolve()),
            "evidence_sha256": _file_sha256(output / "pilot-runtime-evidence.json"),
            "training_rows_sha256": rows["sha256"],
            "initial_checkpoint_sha256": initial["sha256"],
            "endpoint_checkpoint_sha256": endpoint["sha256"],
            "final_cleanup": cleanup,
            "quality_certified": False,
            "promotion_allowed": False,
            "training_ablation_allowed": False,
        }
    except BaseException as error:
        failure = {
            "schema": SCHEMA + "/failed",
            "error_type": type(error).__name__,
            "error": str(error),
            "forward_calls": audit.get("forward_calls"),
            "observed_schedule": audit.get("observed_schedule"),
            "quality_certified": False,
            "promotion_allowed": False,
        }
        _write_new(output / "pilot-runtime-FAILED.json", failure)
        raise


__all__ = [
    "PilotRuntimeError",
    "run_pilot",
    "validate_pilot_arguments",
]
