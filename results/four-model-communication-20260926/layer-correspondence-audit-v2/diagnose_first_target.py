"""CPU-only first-case Granite cache/CKA diagnostic for the frozen v1 failure."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any


FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_module(name: str, path: Path) -> Any:
    specification = importlib.util.spec_from_file_location(name, path)
    if specification is None or specification.loader is None:
        raise ValueError(f"cannot import module: {path}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


def load_v1_modules(v1: Path) -> dict[str, Any]:
    """Load the frozen dependency graph in dependency order."""

    modules = {
        "architectures": load_module("mesh_architectures", v1 / "mesh_architectures.py"),
        "rendering": load_module("mesh_rendering", v1 / "mesh_rendering.py"),
        # transfer_runtime imports roster_runtime at module import time.
        "roster": load_module("roster_runtime", v1 / "roster_runtime.py"),
    }
    modules["transfer"] = load_module("transfer_runtime", v1 / "transfer_runtime.py")
    modules["scoring"] = load_module(
        "continuation_scoring", v1 / "continuation_scoring.py"
    )
    modules["metrics"] = load_module("layer_metrics_v1", v1 / "layer_metrics.py")
    return modules


def normalized_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    tensors = manifest.get("tensors")
    if (
        not isinstance(tensors, list)
        or type(manifest.get("tensor_count")) is not int
        or manifest["tensor_count"] != len(tensors)
        or manifest.get("finite") is not True
    ):
        raise ValueError("model manifest is malformed or nonfinite")
    normalized = []
    for row in tensors:
        if not isinstance(row, dict) or row.get("finite") is not True or "device" not in row:
            raise ValueError("model tensor manifest is malformed or nonfinite")
        normalized.append({key: value for key, value in row.items() if key != "device"})
    result = {"tensor_count": len(normalized), "finite": True, "tensors": normalized}
    result["manifest_sha256"] = canonical(result)
    return result


def cache_statistics(cache: Any, architectures: Any, diagnostic: Any, torch: Any) -> dict[str, Any]:
    pairs = architectures.cache_pairs(cache)
    rotated_keys = torch.stack(
        [key[0].transpose(0, 1).reshape(key.shape[2], -1).float() for key, _value in pairs]
    )
    values = torch.stack(
        [value[0].transpose(0, 1).reshape(value.shape[2], -1).float()
         for _key, value in pairs]
    )
    return {
        "rotated_key": diagnostic.layer_statistics(rotated_keys, torch),
        "value": diagnostic.layer_statistics(values, torch),
        "rotated_keys": rotated_keys,
        "values": values,
    }


def roundtrip_errors(original: Any, rebuilt: Any, architectures: Any, torch: Any) -> dict[str, Any]:
    left = architectures.cache_pairs(original)
    right = architectures.cache_pairs(rebuilt)
    if len(left) != len(right):
        raise ValueError("round-trip cache layer count changed")
    key_errors = []
    value_errors = []
    for (left_key, left_value), (right_key, right_value) in zip(left, right):
        key_errors.append(float((left_key.float() - right_key.float()).abs().max().item()))
        value_errors.append(float((left_value.float() - right_value.float()).abs().max().item()))
    return {
        "finite": all(map(lambda value: value < float("inf"), key_errors + value_errors)),
        "key_max_absolute_error": max(key_errors),
        "value_max_absolute_error": max(value_errors),
        "key_max_absolute_error_by_layer": key_errors,
        "value_max_absolute_error_by_layer": value_errors,
    }


def run(args: argparse.Namespace, torch: Any, transformers: Any) -> None:
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU diagnostic refused an initialized CUDA runtime")
    v1 = args.v1_code
    modules = load_v1_modules(v1)
    architectures = modules["architectures"]
    rendering = modules["rendering"]
    roster = modules["roster"]
    transfer = modules["transfer"]
    scoring = modules["scoring"]
    metrics = modules["metrics"]
    source_diagnostic = load_module(
        "source_diagnostic_v2", Path(__file__).resolve().parent / "diagnose_first_source.py"
    )
    payload = json.loads(args.cases.read_text())
    edge = payload["edges"]["phi3_to_granite"]
    case = edge["cases"][0]
    v1_manifest = json.loads(args.v1_model_before.read_text())
    v1_normalized = normalized_manifest(v1_manifest)
    runtime = None
    cache = rebuilt = content = source = aligned = None
    try:
        runtime = roster.NativeRuntime(
            torch, transformers, rendering, {"models": {"granite": edge["target_model_spec"]}},
            "granite", "cpu"
        )
        before = roster.parameter_manifest(torch, runtime.model)
        before_normalized = normalized_manifest(before)
        rendered = rendering.render_natural(runtime.tokenizer, case["raw_case"])
        for field in ("prefix_ids", "geometry", "prefix_sha256", "continuation_ids"):
            if rendered[field] != case["target_render"][field]:
                raise ValueError(f"target render drift: {field}")
        cache = transfer.prefix_cache(runtime, rendered, "layer-audit-native-reference")
        proof = scoring.validate_prefill(
            runtime.trace, rendered["prefix_ids"], model_id="granite",
            purpose="layer-audit-native-reference"
        )
        content = architectures.cache_to_content(cache, runtime.model)
        positions = sorted(set(case["cka_positions"] + case["probe_positions"]))
        chosen = content[:, positions]
        target_key, target_value = chosen.chunk(2, dim=-1)
        native = cache_statistics(cache, architectures, source_diagnostic, torch)
        rebuilt = architectures.content_to_cache(content, runtime.model)
        persisted = {
            "schema": "layer-correspondence-target-numerics-diagnostic/v1",
            "case_id": case["case_id"],
            "article_sha256": case["article_sha256"],
            "target_identity": edge["target_model_spec"]["identity"],
            "execution": {"device": "cpu", "threads": torch.get_num_threads(),
                          "checkpoint_load_dtype": "float16", "execution_dtype": "float32",
                          "attention": "eager", "cuda_initialized": False},
            "native_prefix_trace": runtime.trace,
            "native_prefix_proof": proof,
            "model_before": {"finite": before["finite"],
                             "native_manifest_sha256": before["manifest_sha256"],
                             "normalized_manifest_sha256": before_normalized["manifest_sha256"],
                             "v1_normalized_manifest_sha256": v1_normalized["manifest_sha256"],
                             "matches_v1_ignoring_device": before_normalized == v1_normalized},
            "rotated_key": native["rotated_key"],
            "derotated_key": source_diagnostic.layer_statistics(target_key, torch),
            "value": source_diagnostic.layer_statistics(target_value, torch),
            "roundtrip": roundtrip_errors(cache, rebuilt, architectures, torch),
            **FLAGS,
        }
        write_new(args.output / "target-stats.json", persisted)

        source_binding = case["capture"]["file"]
        source_path = Path(source_binding["path"])
        if (source_path.stat().st_size != source_binding["bytes"]
                or source_diagnostic.digest(source_path) != source_binding["sha256"]):
            raise ValueError("source capture binding changed")
        saved = torch.load(source_path, map_location="cpu", weights_only=True)
        plan = rendering.alignment_plan(saved["source_geometry"], rendered["geometry"])
        weights = plan.to_dense()[positions].to(dtype=torch.float32)
        source = saved["source"].to(dtype=torch.float32)
        aligned = torch.matmul(weights.unsqueeze(0), source)
        source_key = aligned[:, [positions.index(p) for p in case["cka_positions"]]].chunk(2, dim=-1)[0]
        target_cka_key = target_key[:, [positions.index(p) for p in case["cka_positions"]]]
        cka: dict[str, Any]
        try:
            scores = metrics.centered_linear_cka(source_key, target_cka_key, torch)
            cka = {"succeeded": True, "shape": list(scores.shape), "finite": bool(torch.isfinite(scores).all()),
                   "minimum": float(scores.min().item()), "maximum": float(scores.max().item()),
                   "scores": scores.tolist()}
        except BaseException as exc:
            cka = {"succeeded": False, "error_type": type(exc).__name__, "error": repr(exc)}
        write_new(args.output / "cka-attempt.json", {"case_id": case["case_id"], "key_cka": cka, **FLAGS})

        after = roster.parameter_manifest(torch, runtime.model)
        after_normalized = normalized_manifest(after)
        if torch.cuda.is_initialized():
            raise RuntimeError("CPU diagnostic initialized CUDA")
        write_new(args.output / "model-after.json", {
            "finite": after["finite"], "native_manifest_sha256": after["manifest_sha256"],
            "normalized_manifest_sha256": after_normalized["manifest_sha256"],
            "matches_before_ignoring_device": after_normalized == before_normalized,
            "matches_v1_ignoring_device": after_normalized == v1_normalized, **FLAGS,
        })
    finally:
        del aligned, source, content, rebuilt, cache, runtime
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--v1-code", type=Path, required=True)
    parser.add_argument("--v1-model-before", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    import torch

    if args.validate_only:
        modules = load_v1_modules(args.v1_code)
        if torch.cuda.is_initialized():
            raise RuntimeError("import closure initialized CUDA")
        print(json.dumps({"validated": True, "cuda_initialized": False,
                          "modules": sorted(modules)}, sort_keys=True))
        return
    if args.cases is None or args.v1_model_before is None or args.output is None:
        parser.error("--cases, --v1-model-before, and --output are required for diagnosis")
    import transformers  # type: ignore[import-not-found]

    run(args, torch, transformers)


if __name__ == "__main__":
    main()
