#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""Per-prefix functional cache oracle with a sealed calibration/evaluation boundary."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F


REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "results/four-model-communication-20260926"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "research"))

from router.research.real_kv_transfer.mesh_adapter import (  # noqa: E402
    PositionAwareAdapter,
    map_content,
)
from router.research.real_kv_transfer.mesh_architectures import (  # noqa: E402
    content_to_cache,
)
from router.research.real_kv_transfer.mesh_campaign import (  # noqa: E402
    ModelRuntime,
    file_digest,
    initialize_runtime,
    load_adapter,
)
from router.research.real_kv_transfer.mesh_data import score_answer  # noqa: E402
from router.research.real_kv_transfer.mesh_rendering import alignment_plan  # noqa: E402

import parameterization as PARAM  # noqa: E402


BASE_SCRIPT = ROOT / "output-span-oracle-diagnostic/run.py"
PROJECTION_SCRIPT = ROOT / "output-span-oracle-diagnostic/projection-controls/run.py"
PREPARE_SCRIPT = HERE / "prepare_calibration.py"
DEFAULT_CALIBRATION = HERE / "calibration-manifest.json"
DEFAULT_MANIFEST = ROOT / "candidate-v3-frozen-local.json"
DEFAULT_CHECKPOINT = ROOT / "mps-qwen-phi-train-scale-v1-memory1/best.pt"
DEFAULT_SELECTION = ROOT / "layer-oracle-diagnostic/selection.json"
DEFAULT_EXACT = ROOT / "data-v1/dev-exact.json"
DEFAULT_NATURAL = ROOT / "data-v1/dev-natural.json"
DEFAULT_SOURCE_CAPTURE = ROOT / "mps-capture-qwen3-dev-v1"
DEFAULT_TARGET_CAPTURE = ROOT / "mps-capture-phi3-dev-v1"
DEFAULT_HYPOTHESIS = ROOT / "functional-span-hypothesis.json"
DEFAULT_LAUNCHER = ROOT / "run-functional-span-v1.py"
DEFAULT_BASIS = (
    ROOT / "output-span-oracle-diagnostic/projection-controls/mps-scaled-v1/basis.json"
)
ARMS = ("mapped", "oracle_functional_span", "oracle_functional_full_cache", "oracle_native_cache")
FIT_ARMS = ("oracle_functional_span", "oracle_functional_full_cache")
ORACLE_FLAGS = {
    "oracle_target_prefill_used": True,
    "quality_certified": False,
    "checkpoint_promotion_allowed": False,
}


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def tensor_digest(value: Tensor) -> str:
    contiguous = value.detach().cpu().contiguous()
    result = hashlib.sha256()
    result.update(f"{contiguous.dtype}:{tuple(contiguous.shape)}".encode())
    result.update(contiguous.view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def load_safe_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    prepare = load_module("functional_span_prepare", PREPARE_SCRIPT)
    prepare.validate_safe_manifest(manifest)
    if manifest.get("schema") != "mesh-functional-span-calibration/v1":
        raise ValueError("unexpected calibration manifest schema")
    return manifest


def verify_capture(case: dict[str, Any], side: str, root: Path) -> Tensor:
    record = case["captures"][side]
    original_entry = {
        "case_id": case["case_id"],
        "case_sha256": record["case_sha256"],
        "file": record["file"],
        "tensor_sha256": record["tensor_sha256"],
        "geometry": record["geometry"],
        "prefix_tokens": record["prefix_tokens"],
    }
    if canonical_digest(original_entry) != record["index_entry_sha256"]:
        raise ValueError(f"{side} capture index entry hash mismatch")
    if record["case_sha256"] != case["original_case_sha256"]:
        raise ValueError(f"{side} capture original case binding mismatch")
    if canonical_digest(record["geometry"]) != record["geometry_sha256"]:
        raise ValueError(f"{side} capture geometry hash mismatch")
    candidate = (root / record["file"]).resolve()
    if not candidate.is_relative_to(root.resolve()) or not candidate.is_file():
        raise ValueError(f"{side} capture path escapes root or is missing")
    if file_digest(candidate) != record["tensor_sha256"]:
        raise ValueError(f"{side} capture file hash mismatch")
    payload = torch.load(candidate, map_location="cpu", weights_only=True)
    content = payload.get("content") if isinstance(payload, dict) else None
    if (
        not isinstance(content, Tensor)
        or content.ndim != 3
        or not content.is_floating_point()
        or not torch.isfinite(content).all()
        or content.shape[1] != record["prefix_tokens"]
    ):
        raise ValueError(f"{side} capture payload is invalid")
    return content.float()


def validate_suffix_trace(trace: list[dict[str, Any]], prefix_tokens: int) -> None:
    if not trace:
        raise AssertionError("receiver trace is empty")
    expected_cache = prefix_tokens
    for index, call in enumerate(trace):
        if (
            call.get("used_native_prefix") is not False
            or call.get("generated_native_prefix") is not False
            or call.get("prefix_tokens_forwarded") != 0
            or call.get("cache_present") is not True
            or call.get("cache_seq_length") != expected_cache
        ):
            raise AssertionError(f"suffix-only trace violation at call {index}")
        count = call.get("input_tokens")
        if not isinstance(count, int) or count <= 0:
            raise AssertionError(f"invalid receiver input count at call {index}")
        expected_cache += count


def generated_extent(token_ids: list[int], eos_ids: set[int] | None) -> int:
    if not eos_ids:
        return len(token_ids)
    return next((index + 1 for index, token in enumerate(token_ids) if token in eos_ids), len(token_ids))


def teacher_kl(
    candidate_logits: Tensor, teacher_logits: Tensor, token_ids: list[int], eos_ids: set[int] | None
) -> Tensor:
    count = generated_extent(token_ids, eos_ids)
    if count <= 0 or candidate_logits.shape != teacher_logits.shape or candidate_logits.shape[0] < count:
        raise ValueError("teacher KL tensors or generated targets are invalid")
    candidate = candidate_logits[:count].float()
    teacher = teacher_logits[:count].to(candidate.device).float()
    if not torch.isfinite(candidate).all() or not torch.isfinite(teacher).all():
        raise FloatingPointError("teacher KL received nonfinite logits")
    per_token = F.kl_div(
        F.log_softmax(candidate, dim=-1), F.softmax(teacher, dim=-1), reduction="none"
    ).sum(dim=-1)
    return per_token.mean()


def runtime_logits(
    runtime: ModelRuntime,
    content: Tensor,
    input_ids: list[int],
    keep: int,
    prefix_tokens: int,
) -> tuple[Tensor, list[dict[str, Any]]]:
    runtime.trace.clear()
    output = runtime.model(
        input_ids=runtime.ids(input_ids),
        past_key_values=content_to_cache(content, runtime.model),
        use_cache=False,
        logits_to_keep=keep,
    )
    trace = runtime.trace.copy()
    validate_suffix_trace(trace, prefix_tokens)
    logits = output.logits[0].float()
    if logits.shape[0] != keep or not torch.isfinite(logits).all():
        raise FloatingPointError("receiver returned invalid teacher logits")
    return logits, trace


@torch.no_grad()
def native_probe_teacher(
    runtime: ModelRuntime, native: Tensor, probe: dict[str, Any], prefix_tokens: int
) -> dict[str, Any]:
    suffix = list(probe["suffix_ids"])
    generated: list[int] = []
    cache = content_to_cache(native, runtime.model)
    runtime.trace.clear()
    inputs = suffix
    eos_ids = runtime.eos_ids
    for _ in range(8):
        output = runtime.model(
            input_ids=runtime.ids(inputs), past_key_values=cache, use_cache=True, logits_to_keep=1
        )
        cache = output.past_key_values
        token = int(output.logits[0, -1].float().argmax())
        generated.append(token)
        if token in eos_ids:
            break
        inputs = [token]
    generation_trace = runtime.trace.copy()
    validate_suffix_trace(generation_trace, prefix_tokens)
    teacher_logits, teacher_trace = runtime_logits(
        runtime, native, suffix + generated[:-1], len(generated), prefix_tokens
    )
    response = runtime.tokenizer.decode(generated, skip_special_tokens=True)
    expected = probe.get("expected_answer")
    return {
        **probe,
        "generated_ids": generated,
        "generated_ids_sha256": canonical_digest(generated),
        "teacher_logits": teacher_logits.detach().cpu(),
        "teacher_logits_sha256": tensor_digest(teacher_logits),
        "generation_trace": generation_trace,
        "teacher_trace": teacher_trace,
        "native_response": response,
        "native_correct": (
            score_answer(response, expected, generated[-1] in eos_ids)
            if isinstance(expected, str)
            else None
        ),
    }


def memory_telemetry(device: str) -> dict[str, int | None]:
    if device != "mps" or not torch.backends.mps.is_available():
        return {"current_allocated_bytes": None, "driver_allocated_bytes": None}
    return {
        "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
        "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
    }


def initialize_device(device: str, memory_fraction: float) -> None:
    if device.startswith("mps"):
        initialize_runtime(device, memory_fraction, memory_fraction)
    else:
        initialize_runtime(device, memory_fraction)


def execution_probe_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def dimensions(case: dict[str, Any]) -> tuple[int, int]:
        prefix = len(case["prefix_ids"])
        query = max(len(probe["suffix_ids"]) + 7 for probe in case["probes"])
        return prefix, query

    combined = max(cases, key=lambda case: (sum(dimensions(case)), case["case_id"]))
    attention = max(
        cases,
        key=lambda case: (
            dimensions(case)[1] * sum(dimensions(case)),
            case["case_id"],
        ),
    )
    selected_ids = {combined["case_id"], attention["case_id"]}
    return sorted((case for case in cases if case["case_id"] in selected_ids), key=lambda case: case["case_id"])


def fit_parameterization(
    module: nn.Module,
    runtime: ModelRuntime,
    teachers: list[dict[str, Any]],
    case_id: str,
    arm: str,
    steps: int,
    device: str,
    training_stream: Any,
) -> tuple[Tensor, list[dict[str, Any]]]:
    module = module.to(device)
    optimizer = torch.optim.Adam(module.parameters(), lr=0.01, weight_decay=0.0)
    offset = int(hashlib.sha256(case_id.encode()).hexdigest()[:16], 16) % len(teachers)
    telemetry: list[dict[str, Any]] = []
    eos_ids = runtime.eos_ids
    for step in range(steps):
        step_started = time.perf_counter()
        allocator_before = memory_telemetry(device)
        probe_index = (offset + step) % len(teachers)
        probe = teachers[probe_index]
        optimizer.zero_grad(set_to_none=True)
        content = module()
        candidate, trace = runtime_logits(
            runtime,
            content,
            list(probe["suffix_ids"]) + list(probe["generated_ids"][:-1]),
            len(probe["generated_ids"]),
            content.shape[1],
        )
        loss = teacher_kl(candidate, probe["teacher_logits"], probe["generated_ids"], eos_ids)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite calibration loss at step {step + 1}")
        loss.backward()
        parameters = list(module.parameters())
        if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in parameters):
            raise FloatingPointError(f"invalid calibration gradient at step {step + 1}")
        gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"nonfinite gradient norm at step {step + 1}")
        optimizer.step()
        loss_value = float(loss.detach())
        gradient_norm_value = float(gradient_norm)
        optimizer.zero_grad(set_to_none=True)
        del content, candidate, loss
        if device == "mps":
            torch.mps.empty_cache()
        row = {
            "schema": "mesh-functional-training-step/v1",
            **ORACLE_FLAGS,
            "case_id": case_id,
            "arm": arm,
            "step": step + 1,
            "probe_index": probe_index,
            "probe_id": probe["probe_id"],
            "loss": loss_value,
            "gradient_norm_before_clip": gradient_norm_value,
            "trace": trace,
            "allocator_before_step": allocator_before,
            "allocator_after_cleanup": memory_telemetry(device),
            "step_seconds": time.perf_counter() - step_started,
        }
        training_stream.write(json.dumps(row) + "\n")
        training_stream.flush()
        telemetry.append(row)
        if (step + 1) % 16 == 0 or step + 1 == steps:
            print(
                json.dumps(
                    {
                        "event": "functional_fit_progress",
                        "case_id": case_id,
                        "arm": arm,
                        "step": step + 1,
                        "steps": steps,
                        "loss": loss_value,
                    }
                ),
                flush=True,
            )
    result = module().detach().cpu().float().contiguous()
    return result, telemetry


def run_fit_then_evaluate(
    jobs: list[Any],
    fit_one: Callable[[Any], Any],
    freeze_fits: Callable[[list[Any]], Any],
    load_heldout: Callable[[], Any],
    evaluate: Callable[[list[Any], Any], Any],
) -> Any:
    """Small testable boundary: held-out loading is impossible before all fits freeze."""

    fitted = [fit_one(job) for job in jobs]
    freeze_fits(fitted)
    heldout = load_heldout()
    return evaluate(fitted, heldout)


def build_geometry(checkpoint: Path) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = saved["state_dict"]
    basis, metadata = PARAM.normalized_bases(state["decoder"], state["residual_up"])
    center, scale = PARAM.affine_center_scale(state["bias"], state["y_scale"], state["y_mean"])
    return basis, center, scale, metadata


def _bound_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO / path


def validate_bound_inputs(calibration: dict[str, Any], args: argparse.Namespace) -> None:
    bindings = calibration["bindings"]
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if (
        _bound_path(bindings["checkpoint"]["path"]).resolve() != args.checkpoint.resolve()
        or file_digest(args.checkpoint) != bindings["checkpoint"]["sha256"]
        or checkpoint.get("step") != bindings["checkpoint"]["step"]
        or bindings["checkpoint"]["step"] != 4608
    ):
        raise ValueError("checkpoint SHA or step differs from calibration binding")
    if (
        _bound_path(bindings["hypothesis"]["path"]).resolve() != args.hypothesis.resolve()
        or file_digest(args.hypothesis) != bindings["hypothesis"]["sha256"]
        or file_digest(PREPARE_SCRIPT) != bindings["prepare_code_sha256"]
    ):
        raise ValueError("hypothesis or calibration-preparer binding differs")
    model_manifest = json.loads(args.manifest.read_text())
    phi = model_manifest["models"]["phi3"]
    if (
        _bound_path(bindings["manifest"]["path"]).resolve() != args.manifest.resolve()
        or file_digest(args.manifest) != bindings["manifest"]["sha256"]
        or phi["identity"] != bindings["manifest"]["target_identity"]
        or phi["artifact_manifest"]["manifest_sha256"]
        != bindings["manifest"]["target_artifact_manifest_sha256"]
    ):
        raise ValueError("target model identity or artifacts differ from calibration binding")
    for name, root in (("source_capture", args.source_capture), ("target_capture", args.target_capture)):
        binding = bindings[name]
        if _bound_path(binding["root"]).resolve() != root.resolve():
            raise ValueError(f"{name} root differs from calibration binding")
        if _bound_path(binding["index_path"]).resolve() != (root / "index.json").resolve():
            raise ValueError(f"{name} index path differs from calibration binding")
        observed = {
            "index_sha256": file_digest(root / "index.json"),
            "config_sha256": file_digest(root / "config.json"),
            "done_sha256": file_digest(root / "DONE.json"),
        }
        if any(binding[key] != value for key, value in observed.items()):
            raise ValueError(f"{name} metadata differs from calibration binding")
    basis_report = json.loads(args.basis.read_text())
    basis_summary_path = args.basis.parent / "summary.json"
    basis_summary = json.loads(basis_summary_path.read_text())
    if (
        basis_report.get("schema") != "mesh-projection-controls-basis/v1"
        or basis_report.get("material_numerical_span_discrepancy") is not False
        or len(basis_report.get("layers", [])) != 32
        or any(
            layer.get("normalized_metric", {}).get("retained_rank") != 320
            or layer.get("rank_agreement") is not True
            for layer in basis_report["layers"]
        )
        or basis_summary.get("schema") != "mesh-projection-controls-summary/v1"
        or basis_summary.get("basis_sha256") != file_digest(args.basis)
        or basis_summary.get("native_control_valid") is not True
    ):
        raise ValueError("validated float64 basis report is incomplete or discrepant")


def make_parameterization(
    arm: str, mapped: Tensor, basis: Tensor, center: Tensor, scale: Tensor, device: str
) -> tuple[nn.Module, dict[str, float]]:
    mapped_device = mapped.to(device)
    span = PARAM.SpanCacheParameterization(mapped, basis, center, scale).to(device)
    reconstructed = span.content().detach()
    denominator = max(float(torch.linalg.vector_norm(mapped_device)), torch.finfo(torch.float32).tiny)
    span_delta = reconstructed - mapped_device
    metrics = {
        "mapped_reconstruction_max_abs": float(span_delta.abs().max()),
        "mapped_reconstruction_relative_error": float(torch.linalg.vector_norm(span_delta) / denominator),
        "full_vs_span_initial_max_abs": 0.0,
        "full_vs_span_initial_relative_error": 0.0,
    }
    if metrics["mapped_reconstruction_relative_error"] > 1e-5:
        raise ValueError(
            "mapped cache is outside validated containing span: "
            f"{metrics['mapped_reconstruction_relative_error']}"
        )
    if arm == "oracle_functional_span":
        return span, metrics
    if arm == "oracle_functional_full_cache":
        full = PARAM.FullCacheParameterization(reconstructed.cpu(), center, scale).to(device)
        full_delta = full.content().detach() - reconstructed
        span_norm = max(float(torch.linalg.vector_norm(reconstructed)), torch.finfo(torch.float32).tiny)
        metrics["full_vs_span_initial_max_abs"] = float(full_delta.abs().max())
        metrics["full_vs_span_initial_relative_error"] = float(
            torch.linalg.vector_norm(full_delta) / span_norm
        )
        if metrics["full_vs_span_initial_relative_error"] > 1e-5:
            raise ValueError("full-cache normalized roundtrip differs materially from span initialization")
        del span
        return full, metrics
    raise ValueError(f"unknown fit arm {arm}")


def save_optimized(path: Path, case_id: str, arm: str, content: Tensor) -> dict[str, Any]:
    payload = {"schema": "mesh-functional-content/v1", **ORACLE_FLAGS, "case_id": case_id,
               "arm": arm, "content": content}
    torch.save(payload, path)
    return {"case_id": case_id, "arm": arm, "path": str(path.name),
            "file_sha256": file_digest(path), "content_sha256": tensor_digest(content),
            **ORACLE_FLAGS}


def load_optimized(path: Path, record: dict[str, Any]) -> Tensor:
    if file_digest(path) != record["file_sha256"]:
        raise ValueError("optimized cache file hash mismatch")
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if (
        artifact.get("schema") != "mesh-functional-content/v1"
        or artifact.get("case_id") != record["case_id"]
        or artifact.get("arm") != record["arm"]
        or any(artifact.get(key) != value for key, value in ORACLE_FLAGS.items())
    ):
        raise ValueError("optimized cache artifact provenance differs")
    content = artifact.get("content")
    if (
        not isinstance(content, Tensor)
        or content.ndim != 3
        or not content.is_floating_point()
        or not torch.isfinite(content).all()
        or tensor_digest(content) != record["content_sha256"]
    ):
        raise ValueError("optimized cache content differs from frozen record")
    return content


def load_heldout_after_fits(
    output: Path, base: ModuleType, args: argparse.Namespace, expected_cases: set[str]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    frozen_path = output / "FITS_FROZEN.json"
    if not frozen_path.is_file():
        raise RuntimeError("held-out evaluation cannot load before fits freeze")
    frozen = json.loads(frozen_path.read_text())
    records = frozen.get("records")
    if not isinstance(records, list):
        raise ValueError("frozen fit records must be a list")
    expected_pairs = {(case_id, arm) for case_id in expected_cases for arm in FIT_ARMS}
    observed_pairs = {(record["case_id"], record["arm"]) for record in records}
    if (
        frozen.get("schema") != "mesh-functional-fits-frozen/v1"
        or len(records) != 24
        or observed_pairs != expected_pairs
        or any(frozen.get(key) != value for key, value in ORACLE_FLAGS.items())
    ):
        raise ValueError("frozen fit inventory is incomplete")
    selection, heldout = base.load_cases(args.selection, args.exact, args.natural)
    if {case["id"] for case in heldout} != expected_cases:
        raise ValueError("sealed heldout cases differ from calibrated cases")
    return selection, heldout, records


def fit_case(
    case: dict[str, Any], runtime: ModelRuntime, adapter: PositionAwareAdapter,
    basis: Tensor, center: Tensor, scale: Tensor, args: argparse.Namespace, fit_dir: Path,
    training_stream: Any,
) -> list[dict[str, Any]]:
    source = verify_capture(case, "source", args.source_capture)
    native = verify_capture(case, "target", args.target_capture)
    if (
        canonical_digest(case["prefix_ids"]) != case["prefix_ids_sha256"]
        or canonical_digest(case["prefix_geometry"]) != case["prefix_geometry_sha256"]
        or case["prefix_geometry"] != case["captures"]["target"]["geometry"]
        or len(case["prefix_ids"]) != case["captures"]["target"]["prefix_tokens"]
        or case["prefix_geometry"].get("token_count") != len(case["prefix_ids"])
        or native.shape[1] != len(case["prefix_ids"])
    ):
        raise ValueError("calibration prefix binding mismatch")
    plan = alignment_plan(case["captures"]["source"]["geometry"], case["captures"]["target"]["geometry"], device="cpu")
    mapped = map_content(adapter, source.to(args.device), plan.to(args.device)).detach().cpu().float()
    teachers = [native_probe_teacher(runtime, native.to(args.device), probe, native.shape[1]) for probe in case["probes"]]
    records: list[dict[str, Any]] = []
    for arm in FIT_ARMS:
        print(
            json.dumps(
                {
                    "event": "functional_fit_start",
                    "case_id": case["case_id"],
                    "arm": arm,
                    "steps": args.steps,
                    "probes": len(teachers),
                }
            ),
            flush=True,
        )
        module, initialization = make_parameterization(
            arm, mapped, basis, center, scale, args.device
        )
        content, telemetry = fit_parameterization(
            module,
            runtime,
            teachers,
            case["case_id"],
            arm,
            args.steps,
            args.device,
            training_stream,
        )
        artifact = save_optimized(fit_dir / f"{canonical_digest([case['case_id'], arm])}.pt", case["case_id"], arm, content)
        record = {**artifact, **initialization,
                  "steps": args.steps, "optimizer": "Adam", "learning_rate": 0.01,
                  "gradient_clip_norm": 1.0, "telemetry": telemetry,
                  "probes": [{key: value for key, value in probe.items() if key != "teacher_logits"} for probe in teachers]}
        (fit_dir / f"{canonical_digest([case['case_id'], arm])}.json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)
        del module, content, telemetry
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()
    del source, native, mapped, teachers
    return records


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    native = {row["case_id"]: row for row in rows if row["arm"] == "oracle_native_cache"}
    arms: dict[str, Any] = {}
    for arm in ARMS:
        part = [row for row in rows if row["arm"] == arm]
        exact = [row for row in part if row["kind"] == "exact"]
        natural = [row for row in part if row["kind"] == "natural"]
        delta = (sum(row["nll"] - native[row["case_id"]]["nll"] for row in natural) / len(natural)) if natural else None
        complete = len(natural) == 4 and all(row["scored_tokens"] == 64 for row in natural)
        correct = sum(row["correct"] for row in exact)
        arms[arm] = {**ORACLE_FLAGS, "exact_correct": correct, "exact_cases": len(exact),
                     "natural_documents": len(natural), "all_natural_scored_64": complete,
                     "mean_nll": sum(row["nll"] for row in natural) / len(natural) if natural else None,
                     "mean_paired_native_nll_delta": delta,
                     "descriptive_rescue": bool(correct == 8 and complete and delta is not None and delta <= 0.02)}
    paired: dict[str, Any] = {}
    for case_id in native:
        by_arm = {row["arm"]: row for row in rows if row["case_id"] == case_id}
        if by_arm["oracle_native_cache"]["kind"] == "exact":
            paired[case_id] = {
                "kind": "exact",
                "native_correct": by_arm["oracle_native_cache"]["correct"],
                "mapped_correct": by_arm["mapped"]["correct"],
                "span_correct": by_arm["oracle_functional_span"]["correct"],
                "full_correct": by_arm["oracle_functional_full_cache"]["correct"],
                "span_pairwise_rescue": bool(by_arm["oracle_functional_span"]["correct"]),
                "full_pairwise_rescue": bool(by_arm["oracle_functional_full_cache"]["correct"]),
            }
        else:
            native_nll = by_arm["oracle_native_cache"]["nll"]
            paired[case_id] = {
                "kind": "natural",
                "mapped_nll_delta": by_arm["mapped"]["nll"] - native_nll,
                "span_nll_delta": by_arm["oracle_functional_span"]["nll"] - native_nll,
                "full_nll_delta": by_arm["oracle_functional_full_cache"]["nll"] - native_nll,
            }
    return {"schema": "mesh-functional-span-summary/v1", **ORACLE_FLAGS,
            "native_control_valid": arms["oracle_native_cache"]["exact_correct"] == 8 and arms["oracle_native_cache"]["all_natural_scored_64"],
            "arms": arms, "paired_cases": paired,
            "interpretation": "Pairwise finite-prefix oracle evidence only; no source-only qualification or checkpoint promotion."}


def run(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(f"refusing to reuse output: {args.output}")
    args.output.mkdir(parents=True)
    phase = "static_validation"
    try:
        calibration = load_safe_manifest(args.calibration)
        validate_bound_inputs(calibration, args)
        manifest = json.loads(args.manifest.read_text())
        basis, center, scale, basis_metadata = build_geometry(args.checkpoint)
        cases = list(calibration["cases"])
        if args.execution_probe:
            cases = execution_probe_cases(cases)
            if len(cases) != 2:
                raise ValueError("execution probe requires two distinct predeclared stress cases")
            args.steps = 4
        config = {"schema": "mesh-functional-span-config/v1", **ORACLE_FLAGS,
                  "execution_probe": args.execution_probe, "steps": args.steps,
                  "fit_cases": len(cases), "fit_case_ids": [case["case_id"] for case in cases],
                  "total_updates": len(cases) * len(FIT_ARMS) * args.steps,
                  "optimizer": {"name": "Adam", "lr": 0.01, "betas": [0.9, 0.999], "weight_decay": 0.0, "clip_norm": 1.0},
                  "arms": list(ARMS), "fit_arms": list(FIT_ARMS), "device": args.device,
                  "dtype": args.dtype, "attention": args.attention, "memory_fraction": args.memory_fraction,
                  "checkpoint_sha256": file_digest(args.checkpoint), "calibration_manifest_sha256": file_digest(args.calibration),
                  "run_script_sha256": file_digest(Path(__file__)), "parameterization_sha256": file_digest(HERE / "parameterization.py"),
                  "prepare_script_sha256": file_digest(PREPARE_SCRIPT), "base_script_sha256": file_digest(BASE_SCRIPT),
                  "projection_script_sha256": file_digest(PROJECTION_SCRIPT), "basis_report_sha256": file_digest(args.basis),
                  "basis_summary_sha256": file_digest(args.basis.parent / "summary.json"),
                  "launcher_sha256": file_digest(DEFAULT_LAUNCHER),
                  "capture_bindings": {name: calibration["bindings"][name] for name in ("source_capture", "target_capture")},
                  "selection_binding": calibration["bindings"]["selection"],
                  "source_file_bindings": calibration["bindings"]["source_files"],
                  "hypothesis_sha256": file_digest(args.hypothesis)}
        config["config_sha256"] = canonical_digest(config)
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (args.output / "basis-metadata.json").write_text(json.dumps(basis_metadata, indent=2) + "\n")
        phase = "load_runtime"
        initialize_device(args.device, args.memory_fraction)
        runtime = ModelRuntime(manifest, "phi3", args.device, args.dtype, args.attention)
        runtime.model.requires_grad_(False)
        source_spec, target_spec = manifest["models"]["qwen3"], manifest["models"]["phi3"]
        adapter, saved = load_adapter(args.checkpoint, args.device, source_identity=source_spec["identity"], target_identity=target_spec["identity"])
        if not isinstance(adapter, PositionAwareAdapter) or saved.get("schema") != "mesh-directed-adapter/v2":
            raise ValueError("functional oracle requires frozen V2 adapter")
        adapter.eval().requires_grad_(False)
        del saved
        gc.collect()
        fit_dir = args.output / "optimized"
        fit_dir.mkdir()
        phase = "fit"
        all_fit_records: list[dict[str, Any]] = []
        with (args.output / "calibration-training.jsonl").open("x") as training_stream:
            for case in cases:
                all_fit_records.extend(
                    fit_case(
                        case,
                        runtime,
                        adapter,
                        basis,
                        center,
                        scale,
                        args,
                        fit_dir,
                        training_stream,
                    )
                )
        expected_fit_pairs = {
            (case["case_id"], arm) for case in cases for arm in FIT_ARMS
        }
        observed_fit_pairs = {
            (record["case_id"], record["arm"]) for record in all_fit_records
        }
        if len(all_fit_records) != len(expected_fit_pairs) or observed_fit_pairs != expected_fit_pairs:
            raise RuntimeError("fit inventory is incomplete or duplicated")
        frozen = {"schema": "mesh-functional-fits-frozen/v1", **ORACLE_FLAGS,
                  "execution_probe": args.execution_probe, "records": all_fit_records}
        (args.output / "FITS_FROZEN.json").write_text(json.dumps(frozen, indent=2) + "\n")
        if args.execution_probe:
            (args.output / "DONE.json").write_text(json.dumps({"schema": "mesh-functional-execution-probe-done/v1", **ORACLE_FLAGS,
                                                               "execution_probe": True, "heldout_evaluation_performed": False,
                                                               "fits_frozen_sha256": file_digest(args.output / "FITS_FROZEN.json")}, indent=2) + "\n")
            return

        phase = "sealed_evaluation"
        base = load_module("functional_span_base", BASE_SCRIPT)
        expected_cases = {case["case_id"] for case in cases}
        selection, heldout, frozen_records = load_heldout_after_fits(
            args.output, base, args, expected_cases
        )
        bindings = calibration["bindings"]
        source_files = bindings["source_files"]
        case_bindings = {item["case_id"]: item["original_case_sha256"] for item in cases}
        if (
            _bound_path(bindings["selection"]["path"]).resolve() != args.selection.resolve()
            or file_digest(args.selection) != bindings["selection"]["file_sha256"]
            or selection["selection_sha256"] != bindings["selection"]["selection_sha256"]
            or _bound_path(source_files["dev_exact"]["path"]).resolve() != args.exact.resolve()
            or _bound_path(source_files["dev_natural"]["path"]).resolve() != args.natural.resolve()
            or file_digest(args.exact) != source_files["dev_exact"]["sha256"]
            or file_digest(args.natural) != source_files["dev_natural"]["sha256"]
            or any(base.digest(case) != case_bindings[case["id"]] for case in heldout)
        ):
            raise ValueError("sealed evaluation files or case identities differ from calibration bindings")
        captures = base.CapturePair(args.source_capture, args.target_capture, args.device)
        captures.require_identities(source_spec["identity"], target_spec["identity"],
                                    source_artifacts_sha256=source_spec["artifact_manifest"]["manifest_sha256"],
                                    target_artifacts_sha256=target_spec["artifact_manifest"]["manifest_sha256"])
        optimized = {(record["case_id"], record["arm"]): record for record in frozen_records}
        rows: list[dict[str, Any]] = []
        with (args.output / "rows.jsonl").open("x") as stream:
            for case in heldout:
                rendered = runtime.render(case)
                capture = captures.load(case)
                native = capture["target"].to(args.device).float()
                mapped = map_content(adapter, capture["source"].to(args.device), capture["alignment"].to(args.device))
                contents = {"mapped": mapped, "oracle_native_cache": native}
                for arm in FIT_ARMS:
                    record = optimized[(case["id"], arm)]
                    contents[arm] = load_optimized(fit_dir / record["path"], record).to(args.device)
                for arm in ARMS:
                    row, _ = base.evaluate_arm(runtime, adapter, case, rendered, arm, contents[arm], native, args.max_new_tokens)
                    for key, value in list(row.items()):
                        if key.endswith("trace"):
                            validate_suffix_trace(value, len(rendered["prefix_ids"]))
                    row.update(schema="mesh-functional-span-row/v1", **ORACLE_FLAGS,
                               config_sha256=config["config_sha256"], selection_sha256=selection["selection_sha256"])
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    rows.append(row)
                del native, mapped, contents
                if args.device == "mps":
                    torch.mps.empty_cache()
        result = summarize(rows)
        if len(rows) != 48 or not result["native_control_valid"]:
            raise RuntimeError("final evaluation row count or native control failed")
        result.update(rows=len(rows), config_sha256=config["config_sha256"], selection_sha256=selection["selection_sha256"])
        (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        (args.output / "DONE.json").write_text(json.dumps({"schema": "mesh-functional-span-done/v1", **ORACLE_FLAGS,
                                                           "rows": len(rows), "summary_sha256": file_digest(args.output / "summary.json")}, indent=2) + "\n")
    except Exception as error:
        failed = {"schema": "mesh-functional-span-failed/v1", **ORACLE_FLAGS, "phase": phase,
                  "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc()}
        (args.output / "FAILED.json").write_text(json.dumps(failed, indent=2) + "\n")
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--basis", type=Path, default=DEFAULT_BASIS)
    parser.add_argument("--hypothesis", type=Path, default=DEFAULT_HYPOTHESIS)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--exact", type=Path, default=DEFAULT_EXACT)
    parser.add_argument("--natural", type=Path, default=DEFAULT_NATURAL)
    parser.add_argument("--source-capture", type=Path, default=DEFAULT_SOURCE_CAPTURE)
    parser.add_argument("--target-capture", type=Path, default=DEFAULT_TARGET_CAPTURE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--attention", default="eager")
    parser.add_argument("--memory-fraction", type=float, default=0.75)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--execution-probe", action="store_true")
    args = parser.parse_args()
    if not args.execution_probe and args.steps != 64:
        parser.error("full functional oracle requires exactly 64 steps")
    if args.memory_fraction > 0.75:
        parser.error("memory fraction must not exceed 0.75")
    return args


if __name__ == "__main__":
    run(parse_args())
