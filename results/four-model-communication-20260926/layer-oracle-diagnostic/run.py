#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""Development-only layer substitution oracle for Qwen3 -> Phi3.

This diagnostic intentionally uses saved native Phi prefix cache content. It is
never a source-only inference path and can never qualify a mesh route.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F


REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "research"))

from router.research.real_kv_transfer.mesh_adapter import (  # noqa: E402
    PositionAwareAdapter,
    map_content,
)
from router.research.real_kv_transfer.mesh_architectures import content_to_cache  # noqa: E402
from router.research.real_kv_transfer.mesh_campaign import (  # noqa: E402
    CapturePair,
    ModelRuntime,
    digest,
    exact_answer_ids,
    file_digest,
    initialize_runtime,
    load_adapter,
)
from router.research.real_kv_transfer.mesh_data import score_answer  # noqa: E402


ROOT = REPO / "results/four-model-communication-20260926"
DEFAULT_MANIFEST = ROOT / "candidate-v3-frozen-local.json"
DEFAULT_CHECKPOINT = ROOT / "mps-qwen-phi-train-v2/best.pt"
DEFAULT_SELECTION = Path(__file__).with_name("selection.json")
DEFAULT_EXACT = ROOT / "data-v1/dev-exact.json"
DEFAULT_NATURAL = ROOT / "data-v1/dev-natural.json"
DEFAULT_SOURCE_CAPTURE = ROOT / "mps-capture-qwen3-dev-v1"
DEFAULT_TARGET_CAPTURE = ROOT / "mps-capture-phi3-dev-v1"
ARMS = (
    "mapped",
    "oracle_native_layer0",
    "oracle_native_bottom_half",
    "oracle_native_top_half",
    "oracle_all_native",
)


def tensor_digest(value: torch.Tensor) -> str:
    contiguous = value.detach().cpu().contiguous()
    result = hashlib.sha256()
    result.update(f"{contiguous.dtype}:{tuple(contiguous.shape)}".encode())
    result.update(contiguous.view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def load_and_validate_cases(
    selection_path: Path, exact_path: Path, natural_path: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    selection = json.loads(selection_path.read_text())
    if (
        selection.get("schema") != "mesh-layer-oracle-selection/v1"
        or selection.get("quality_certified") is not False
        or selection.get("oracle_target_prefill_used") is not True
    ):
        raise ValueError("invalid oracle selection contract")
    expected_files = {
        "dev_exact": (exact_path, selection["source_files"]["dev_exact"]),
        "dev_natural": (natural_path, selection["source_files"]["dev_natural"]),
    }
    for _name, (path, record) in expected_files.items():
        if file_digest(path) != record["sha256"]:
            raise ValueError(f"selected source file changed: {path}")
    exact_cases = json.loads(exact_path.read_text())
    natural_cases = json.loads(natural_path.read_text())
    all_cases = exact_cases + natural_cases
    by_id = {case["id"]: case for case in all_cases}
    if len(by_id) != len(all_cases):
        raise ValueError("development case IDs are not unique")
    cases = []
    for record in selection["cases"]:
        case = by_id.get(record["id"])
        if case is None or digest(case) != record["case_sha256"]:
            raise ValueError(f"selected case changed: {record['id']}")
        category = "natural" if "continuation" in case else case["category"]
        if category != record["category"]:
            raise ValueError("selected case category changed")
        cases.append(case)
    counts = {category: sum(record["category"] == category for record in selection["cases"])
              for category in ("comparison", "lookup", "prose", "relation", "natural")}
    if counts != {"comparison": 2, "lookup": 2, "prose": 2, "relation": 2, "natural": 4}:
        raise ValueError("oracle selection must contain two/category exact and four natural")
    rule_selected_ids: list[str] = []
    for category in sorted({case["category"] for case in exact_cases}):
        rule_selected_ids.extend(
            case["id"]
            for case in sorted(
                (case for case in exact_cases if case["category"] == category),
                key=lambda case: case["id"],
            )[:2]
        )
    rule_selected_ids.extend(
        case["id"] for case in sorted(natural_cases, key=lambda case: case["id"])[:4]
    )
    if [record["id"] for record in selection["cases"]] != rule_selected_ids:
        raise ValueError("selected case IDs differ from the frozen outcome-blind rule")
    frozen = {
        "source_files": selection["source_files"],
        "cases": selection["cases"],
        "selection_rule": selection["selection_rule"],
    }
    if digest(frozen) != selection["selection_sha256"]:
        raise ValueError("selection fingerprint mismatch")
    return selection, cases


def static_validate(args: argparse.Namespace) -> dict[str, Any]:
    selection, cases = load_and_validate_cases(args.selection, args.exact, args.natural)
    manifest = json.loads(args.manifest.read_text())
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("schema") != "mesh-directed-adapter/v2":
        raise ValueError("diagnostic requires the selected V2 position-aware checkpoint")
    if checkpoint.get("quality_certified") is not False:
        raise ValueError("diagnostic checkpoint must remain uncertified")
    provenance = checkpoint["provenance"]
    if provenance["source_identity"] != manifest["models"]["qwen3"]["identity"]:
        raise ValueError("checkpoint source identity differs from manifest")
    if provenance["target_identity"] != manifest["models"]["phi3"]["identity"]:
        raise ValueError("checkpoint target identity differs from manifest")
    source_index = json.loads((args.source_capture / "index.json").read_text())
    target_index = json.loads((args.target_capture / "index.json").read_text())
    selected_ids = {case["id"] for case in cases}
    if not selected_ids <= {row["case_id"] for row in source_index}:
        raise ValueError("source captures do not cover every selected case")
    if not selected_ids <= {row["case_id"] for row in target_index}:
        raise ValueError("target captures do not cover every selected case")
    if not (args.source_capture / "DONE.json").exists() or not (
        args.target_capture / "DONE.json"
    ).exists():
        raise ValueError("paired development captures are incomplete")
    return {
        "schema": "mesh-layer-oracle-static-validation/v1",
        "quality_certified": False,
        "oracle_target_prefill_used": True,
        "cases": len(cases),
        "selection_sha256": selection["selection_sha256"],
        "checkpoint_sha256": file_digest(args.checkpoint),
        "checkpoint_step": checkpoint["step"],
        "source_capture_config_sha256": file_digest(args.source_capture / "config.json"),
        "target_capture_config_sha256": file_digest(args.target_capture / "config.json"),
        "v2_output_span_bound": {
            "maximum_affine_rank_per_target_layer": (
                checkpoint["dimensions"]["rank"] + checkpoint["dimensions"]["residual_rank"]
            ),
            "formula": (
                "center = bias * y_scale + y_mean; directions are rows of decoder and "
                "residual_up after coordinatewise y_scale"
            ),
            "native_projection_arm_included": False,
            "reason": (
                "An exact 32-layer projection of every full-prefix native token into the "
                "6144-wide decoder span adds a large independent CPU/GPU matrix workload; "
                "retain this as a separately bounded oracle probe rather than confound the "
                "layer-substitution diagnostic."
            ),
        },
        "language_model_loaded": False,
        "gpu_used": False,
    }


def arm_content(
    arm: str, mapped: torch.Tensor, native: torch.Tensor
) -> tuple[torch.Tensor, list[int]]:
    if mapped.shape != native.shape:
        raise ValueError("mapped and native cache content shapes differ")
    layers = mapped.shape[0]
    half = layers // 2
    substitutions = {
        "mapped": [],
        "oracle_native_layer0": [0],
        "oracle_native_bottom_half": list(range(half)),
        "oracle_native_top_half": list(range(half, layers)),
        "oracle_all_native": list(range(layers)),
    }[arm]
    result = mapped.clone()
    if substitutions:
        result[substitutions] = native[substitutions].to(result.dtype)
    return result, substitutions


def layer_errors(
    content: torch.Tensor, native: torch.Tensor, adapter: PositionAwareAdapter
) -> list[dict[str, float | int]]:
    difference = content.float() - native.float()
    normalized = difference / adapter.y_scale
    return [
        {
            "layer": layer,
            "raw_mse": difference[layer].square().mean().item(),
            "normalized_mse": normalized[layer].square().mean().item(),
        }
        for layer in range(content.shape[0])
    ]


@torch.no_grad()
def exact_teacher_loss(
    runtime: ModelRuntime,
    rendered: dict[str, Any],
    answer_ids: list[int],
    content: torch.Tensor | None,
) -> tuple[float, torch.Tensor, list[dict[str, Any]]]:
    inputs = rendered["suffix_ids"] + answer_ids[:-1]
    runtime.trace.clear()
    if content is None:
        inputs = rendered["prefix_ids"] + inputs
        runtime._native_prefix_length = len(rendered["prefix_ids"])
        cache = None
    else:
        cache = content_to_cache(content, runtime.model)
    try:
        output = runtime.model(
            input_ids=runtime.ids(inputs),
            past_key_values=cache,
            use_cache=False,
            logits_to_keep=len(answer_ids),
        )
    finally:
        runtime._native_prefix_length = 0
    logits = output.logits.float()
    labels = runtime.ids(answer_ids)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.flatten())
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite exact teacher loss")
    return float(loss), logits.detach().cpu(), runtime.trace.copy()


def ensure_suffix_only(trace: list[dict[str, Any]]) -> None:
    if not trace or any(call["used_native_prefix"] for call in trace):
        raise AssertionError("oracle cache arm forwarded a native prefix")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "schema": "mesh-layer-oracle-summary/v1",
        "quality_certified": False,
        "oracle_target_prefill_used": True,
        "scope": "development-only target-native-layer substitution diagnostic",
        "arms": {},
    }
    for arm in ARMS:
        part = [row for row in rows if row["arm"] == arm]
        exact = [row for row in part if row["kind"] == "exact"]
        natural = [row for row in part if row["kind"] == "natural"]
        summary["arms"][arm] = {
            "quality_certified": False,
            "oracle_target_prefill_used": True,
            "exact_cases": len(exact),
            "mapped_correct": sum(row["correct"] for row in exact),
            "native_correct": sum(row["native_correct"] for row in exact),
            "native_regressions": sum(
                row["native_correct"] and not row["correct"] for row in exact
            ),
            "mean_gold_teacher_ce": (
                sum(row["gold_teacher_ce"] for row in exact) / len(exact) if exact else None
            ),
            "natural_documents": len(natural),
            "mean_nll": sum(row["nll"] for row in natural) / len(natural) if natural else None,
            "mean_paired_native_nll_delta": (
                sum(row["paired_native_nll_delta"] for row in natural) / len(natural)
                if natural
                else None
            ),
        }
    return summary


def run(args: argparse.Namespace) -> None:
    validation = static_validate(args)
    if args.output.exists():
        raise FileExistsError(f"refusing to reuse oracle output: {args.output}")
    args.output.mkdir(parents=True)
    (args.output / "static-validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    shutil.copy2(args.selection, args.output / "selection.json")
    manifest = json.loads(args.manifest.read_text())
    _selection, cases = load_and_validate_cases(args.selection, args.exact, args.natural)
    source_spec, target_spec = manifest["models"]["qwen3"], manifest["models"]["phi3"]
    initialize_runtime(args.device, args.memory_fraction)
    runtime = ModelRuntime(manifest, "phi3", args.device, args.dtype, args.attention)
    adapter, saved = load_adapter(
        args.checkpoint,
        args.device,
        source_identity=source_spec["identity"],
        target_identity=target_spec["identity"],
    )
    if not isinstance(adapter, PositionAwareAdapter) or saved["schema"] != "mesh-directed-adapter/v2":
        raise ValueError("loaded adapter is not the selected V2 position-aware adapter")
    adapter.eval().requires_grad_(False)
    captures = CapturePair(args.source_capture, args.target_capture, args.device)
    captures.require_identities(
        source_spec["identity"],
        target_spec["identity"],
        source_artifacts_sha256=source_spec["artifact_manifest"]["manifest_sha256"],
        target_artifacts_sha256=target_spec["artifact_manifest"]["manifest_sha256"],
    )
    rows: list[dict[str, Any]] = []
    started = time.time()
    with (args.output / "rows.jsonl").open("x") as stream:
        for case_index, case in enumerate(cases):
            rendered = runtime.render(case)
            capture = captures.load(case)
            source = capture["source"].to(args.device)
            native = capture["target"].to(args.device).float()
            plan = capture["alignment"].to(args.device)
            mapped = map_content(adapter, source, plan)
            if mapped.shape != native.shape:
                raise ValueError("mapped/native content shape mismatch")
            rendering = {
                "prefix_ids_sha256": digest(rendered["prefix_ids"]),
                "prefix_tokens": len(rendered["prefix_ids"]),
                "geometry_sha256": digest(rendered["geometry"]),
            }
            if "continuation" in case:
                native_measurement = runtime.continuation_nll(rendered)
                native_nll = native_measurement["nll"]
                rendering.update(
                    suffix_or_continuation_ids_sha256=digest(rendered["continuation_ids"]),
                    teacher_label_ids_sha256=digest(rendered["target_ids"]),
                    teacher_label_tokens=len(rendered["target_ids"]),
                )
                for arm in ARMS:
                    content, substituted = arm_content(arm, mapped, native)
                    measurement = runtime.continuation_nll(
                        rendered, content_to_cache(content, runtime.model)
                    )
                    ensure_suffix_only(measurement["forward_trace"])
                    row = {
                        "schema": "mesh-layer-oracle-row/v1",
                        "quality_certified": False,
                        "oracle_target_prefill_used": True,
                        "case_id": case["id"],
                        "case_index": case_index,
                        "case_sha256": digest(case),
                        "kind": "natural",
                        "category": "natural",
                        "arm": arm,
                        "native_layers_substituted": substituted,
                        "content_sha256": tensor_digest(content),
                        "native_content_sha256": tensor_digest(native),
                        "rendering": rendering,
                        "nll": measurement["nll"],
                        "native_nll": native_nll,
                        "paired_native_nll_delta": measurement["nll"] - native_nll,
                        "scored_tokens": measurement["scored_tokens"],
                        "forward_trace": measurement["forward_trace"],
                        "per_layer_error": layer_errors(content, native, adapter),
                    }
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    rows.append(row)
            else:
                answer_ids = exact_answer_ids(runtime, rendered, case["answer"])
                native_answer = runtime.answer(rendered, max_new_tokens=args.max_new_tokens)
                native_correct = score_answer(
                    native_answer["response"], case["answer"], native_answer["terminated"]
                )
                native_ce, native_logits, _native_trace = exact_teacher_loss(
                    runtime, rendered, answer_ids, None
                )
                rendering.update(
                    suffix_or_continuation_ids_sha256=digest(rendered["suffix_ids"]),
                    teacher_label_ids_sha256=digest(answer_ids),
                    teacher_label_tokens=len(answer_ids),
                )
                for arm in ARMS:
                    content, substituted = arm_content(arm, mapped, native)
                    answer = runtime.answer(
                        rendered, mode="mapped", content=content, max_new_tokens=args.max_new_tokens
                    )
                    ensure_suffix_only(answer["forward_trace"])
                    teacher_ce, logits, teacher_trace = exact_teacher_loss(
                        runtime, rendered, answer_ids, content
                    )
                    ensure_suffix_only(teacher_trace)
                    row = {
                        "schema": "mesh-layer-oracle-row/v1",
                        "quality_certified": False,
                        "oracle_target_prefill_used": True,
                        "case_id": case["id"],
                        "case_index": case_index,
                        "case_sha256": digest(case),
                        "kind": "exact",
                        "category": case["category"],
                        "arm": arm,
                        "native_layers_substituted": substituted,
                        "content_sha256": tensor_digest(content),
                        "native_content_sha256": tensor_digest(native),
                        "rendering": rendering,
                        "gold": case["answer"],
                        "response": answer["response"],
                        "tokens": answer["tokens"],
                        "terminated": answer["terminated"],
                        "correct": score_answer(
                            answer["response"], case["answer"], answer["terminated"]
                        ),
                        "native_response": native_answer["response"],
                        "native_correct": native_correct,
                        "gold_teacher_ce": teacher_ce,
                        "native_gold_teacher_ce": native_ce,
                        "paired_native_ce_delta": teacher_ce - native_ce,
                        "teacher_logits_max_abs_delta_vs_native": (
                            logits - native_logits
                        ).abs().max().item(),
                        "teacher_argmax_matches_native": bool(
                            torch.equal(logits.argmax(-1), native_logits.argmax(-1))
                        ),
                        "generation_forward_trace": answer["forward_trace"],
                        "teacher_forward_trace": teacher_trace,
                        "per_layer_error": layer_errors(content, native, adapter),
                    }
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    rows.append(row)
            print(json.dumps({"case": case["id"], "done": case_index + 1, "total": len(cases)}), flush=True)
            del source, native, mapped, plan
            if runtime.device.type == "mps":
                torch.mps.empty_cache()
    summary = summarize(rows)
    summary.update(
        selection_sha256=validation["selection_sha256"],
        checkpoint_sha256=validation["checkpoint_sha256"],
        runtime_seconds=time.time() - started,
        receiver_model="phi3",
        source_model_loaded=False,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "DONE.json").write_text(
        json.dumps(
            {
                "schema": "mesh-layer-oracle-done/v1",
                "quality_certified": False,
                "oracle_target_prefill_used": True,
                "rows": len(rows),
                "summary_sha256": file_digest(args.output / "summary.json"),
            },
            indent=2,
        )
        + "\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--exact", type=Path, default=DEFAULT_EXACT)
    parser.add_argument("--natural", type=Path, default=DEFAULT_NATURAL)
    parser.add_argument("--source-capture", type=Path, default=DEFAULT_SOURCE_CAPTURE)
    parser.add_argument("--target-capture", type=Path, default=DEFAULT_TARGET_CAPTURE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--attention", default="eager")
    parser.add_argument("--memory-fraction", type=float, default=0.3)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if not args.validate_only and args.output is None:
        parser.error("--output is required unless --validate-only is used")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.validate_only:
        print(json.dumps(static_validate(arguments), indent=2))
    else:
        run(arguments)
