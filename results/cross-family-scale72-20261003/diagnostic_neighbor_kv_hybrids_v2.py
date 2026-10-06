"""Diagnose native/mapped K/V contributions on frozen neighbor-margin development cases."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import traceback
from typing import Any, Iterable


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
OUTPUT = ROOT / "neighbor-kv-hybrid-v1"
CHECKPOINT_SHA256 = "430e54a5990af6fefc442e055ff4df9edb6cd4f5a3e66e4151dda93fc2c58ec2"
STEPS = (0, 32, 64, 96, 128)
LENGTHS = (1024, 2048, 4096, 8192)
CONTEXTS = ("original", "swapped")
ARMS = ("native_k_native_v", "mapped_k_mapped_v", "native_k_mapped_v", "mapped_k_native_v")
SOURCE_FILES = {"evaluate_neighbor_margin_v1.py", "supervise_neighbor_margin_evaluation_v1.py"}


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def tensor_sha(tensor: Any) -> str:
    raw = tensor.detach().cpu().float().contiguous().view(-1).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def append(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()


def normalized(value: str) -> str:
    return value.casefold().strip().strip(". !\n")


def cache_pairs(cache: Any) -> tuple[tuple[Any, Any], ...]:
    if hasattr(cache, "to_legacy_cache"):
        return tuple(cache.to_legacy_cache())
    if hasattr(cache, "layers"):
        return tuple((layer.keys, layer.values) for layer in cache.layers)
    return tuple(cache)


def validate_cache_pair(native: Any, mapped: Any) -> dict[str, Any]:
    native_layers, mapped_layers = cache_pairs(native), cache_pairs(mapped)
    if not native_layers or len(native_layers) != len(mapped_layers):
        raise ValueError("native/mapped cache layer geometry differs")
    length = None
    for index, ((native_k, native_v), (mapped_k, mapped_v)) in enumerate(
        zip(native_layers, mapped_layers, strict=True)
    ):
        tensors = (native_k, native_v, mapped_k, mapped_v)
        if any(not bool(tensor.isfinite().all()) for tensor in tensors):
            raise FloatingPointError(f"nonfinite cache tensor at layer {index}")
        if native_k.shape != mapped_k.shape or native_v.shape != mapped_v.shape:
            raise ValueError(f"native/mapped cache shape differs at layer {index}")
        if native_k.dtype != mapped_k.dtype or native_v.dtype != mapped_v.dtype:
            raise ValueError(f"native/mapped cache dtype differs at layer {index}")
        if native_k.device != mapped_k.device or native_v.device != mapped_v.device:
            raise ValueError(f"native/mapped cache device differs at layer {index}")
        current = int(native_k.shape[-2])
        if int(native_v.shape[-2]) != current or int(mapped_k.shape[-2]) != current:
            raise ValueError(f"native/mapped cache length differs at layer {index}")
        length = current if length is None else length
        if current != length:
            raise ValueError("cache length differs across layers")
    return {
        "layers": len(native_layers), "tokens": length,
        "key_shape": list(native_layers[0][0].shape),
        "value_shape": list(native_layers[0][1].shape),
        "dtype": str(native_layers[0][0].dtype),
    }


def hybrid_legacy_cache(
    native: Any, mapped: Any, *, key_source: str, value_source: str
) -> tuple[tuple[Any, Any], ...]:
    if key_source not in {"native", "mapped"} or value_source not in {"native", "mapped"}:
        raise ValueError("cache source must be native or mapped")
    validate_cache_pair(native, mapped)
    result = []
    for native_layer, mapped_layer in zip(cache_pairs(native), cache_pairs(mapped), strict=True):
        key = native_layer[0] if key_source == "native" else mapped_layer[0]
        value = native_layer[1] if value_source == "native" else mapped_layer[1]
        result.append((key.clone(), value.clone()))
    return tuple(result)


def arm_sources(arm: str) -> tuple[str, str]:
    values = {
        "native_k_native_v": ("native", "native"),
        "mapped_k_mapped_v": ("mapped", "mapped"),
        "native_k_mapped_v": ("native", "mapped"),
        "mapped_k_native_v": ("mapped", "native"),
    }
    try:
        return values[arm]
    except KeyError as exc:
        raise ValueError("unknown hybrid cache arm") from exc


def reference_index(
    cases: list[dict[str, Any]], rows: list[dict[str, Any]]
) -> dict[tuple[str, str, str], tuple[tuple[int, ...], bool]]:
    case_ids = {case["id"] for case in cases}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("case") not in case_ids:
            raise ValueError("reference row has unknown case")
        grouped[(row["case"], row["arm"])].append(row)
    result: dict[tuple[str, str, str], tuple[tuple[int, ...], bool]] = {}

    def behavior(items: Iterable[dict[str, Any]], label: str) -> tuple[tuple[int, ...], bool]:
        values = {(tuple(item.get("generated_ids", item.get("generated_tokens", []))),
                   item.get("terminated")) for item in items}
        if len(values) != 1:
            raise ValueError(f"reference behavior differs across repeats: {label}")
        tokens, terminated = next(iter(values))
        if not isinstance(terminated, bool) or any(type(token) is not int for token in tokens):
            raise ValueError(f"reference behavior is malformed: {label}")
        return tokens, terminated

    for case in cases:
        case_id = case["id"]
        native = behavior(grouped[(case_id, "native")], "native")
        split = behavior(grouped[(case_id, "split_native")], "split_native")
        if native != split:
            raise ValueError("native and split-native reference behavior differs")
        result[(case_id, "original", "native")] = native
        result[(case_id, "original", "mapped")] = behavior(
            grouped[(case_id, "sparse")], "sparse"
        )
        result[(case_id, "swapped", "native")] = behavior(
            grouped[(case_id, "wrong_native")], "wrong_native"
        )
        result[(case_id, "swapped", "mapped")] = behavior(
            grouped[(case_id, "wrong_source")], "wrong_source"
        )
    if len(result) != len(cases) * 4:
        raise ValueError("reference behavior index is incomplete")
    return result


def decode_from_cache(runtime: Any, cache: Any, suffix: str, expected: str) -> dict[str, Any]:
    import torch
    ids = runtime.target_ids(suffix)
    result = runtime.target(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    first = result.logits[:, -1].float()
    if not bool(torch.isfinite(first).all()):
        raise FloatingPointError("first-token logits are nonfinite")
    answer_ids = runtime.target_tokenizer.encode(expected, add_special_tokens=False)
    if not answer_ids:
        raise ValueError("expected answer tokenized empty")
    expected_nll = float(-first.log_softmax(-1)[0, answer_ids[0]].item())
    if not math.isfinite(expected_nll):
        raise FloatingPointError("expected first-token NLL is nonfinite")
    eos = runtime.target.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    generated: list[int] = []
    terminated = False
    terminal_eos_id = None
    for token_index in range(8):
        token = result.logits[:, -1].argmax(-1)
        token_id = int(token)
        if token_id in eos_ids:
            terminated = True
            terminal_eos_id = token_id
            break
        generated.append(token_id)
        if token_index == 7:
            break
        result = runtime.target(
            input_ids=token[:, None], past_key_values=result.past_key_values,
            use_cache=True, logits_to_keep=1,
        )
        if not bool(torch.isfinite(result.logits).all()):
            raise FloatingPointError("decode logits are nonfinite")
    answer = runtime.target_tokenizer.decode(generated, skip_special_tokens=True).strip()
    return {
        "generated_ids": generated, "terminated": terminated, "answer": answer,
        "terminal_eos_id": terminal_eos_id,
        "correct": terminated and normalized(answer) == normalized(expected),
        "first_token_id": int(first.argmax(-1)),
        "expected_first_token_nll": expected_nll,
        "first_logits_sha256": tensor_sha(first), "finite_logits": True,
    }


def summarize(
    rows: list[dict[str, Any]], cases: list[dict[str, Any]]
) -> dict[str, Any]:
    if len(rows) != 2048:
        raise ValueError("hybrid diagnostic request count differs")
    case_buckets = {case["id"]: case["bucket"] for case in cases}
    if (
        len(cases) != 256 or len(case_buckets) != 256
        or any(not isinstance(case_id, str) or not case_id for case_id in case_buckets)
        or any(type(bucket) is not int or bucket not in LENGTHS
               for bucket in case_buckets.values())
        or Counter(case_buckets.values()) != Counter({bucket: 64 for bucket in LENGTHS})
    ):
        raise ValueError("hybrid diagnostic expected cases differ")
    expected_keys = {
        (case_id, context, arm)
        for case_id in case_buckets for context in CONTEXTS for arm in ARMS
    }
    seen = set()
    groups: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    by_case: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = (row.get("case"), row.get("context"), row.get("arm"))
        if (key not in expected_keys or type(row.get("bucket")) is not int
                or row["bucket"] != case_buckets[row["case"]]):
            raise ValueError("hybrid diagnostic row differs from frozen case product")
        if key in seen:
            raise ValueError("hybrid diagnostic duplicate case/context/arm row")
        seen.add(key)
        groups[(int(row["bucket"]), row["context"], row["arm"])].append(row)
        by_case[(row["case"], row["context"])][row["arm"]] = row
    if seen != expected_keys:
        raise ValueError("hybrid diagnostic frozen case product is incomplete")
    result: dict[str, Any] = {}
    for key, values in sorted(groups.items()):
        if len(values) != 64:
            raise ValueError("hybrid diagnostic group count differs")
        result["/".join(map(str, key))] = {
            "requests": len(values), "correct": sum(bool(row["correct"]) for row in values),
            "reference_parity": sum(bool(row["reference_parity"]) for row in values),
        }
    rescue = Counter()
    for arms in by_case.values():
        if set(arms) != set(ARMS):
            raise ValueError("hybrid diagnostic case product differs")
        native_ok = bool(arms["native_k_native_v"]["correct"])
        mapped_ok = bool(arms["mapped_k_mapped_v"]["correct"])
        for hybrid in ("native_k_mapped_v", "mapped_k_native_v"):
            hybrid_ok = bool(arms[hybrid]["correct"])
            rescue[f"{hybrid}_conditional_rescue"] += int(native_ok and not mapped_ok and hybrid_ok)
            rescue[f"{hybrid}_native_regression"] += int(native_ok and not hybrid_ok)
    return {"groups": result, "conditional_outcomes": dict(sorted(rescue.items()))}


def verify_inputs(root: Path) -> tuple[Any, Any, list[dict[str, Any]], dict[Any, Any], dict[str, Any]]:
    evaluation_source = root / "neighbor-margin-evaluation-src-v1"
    manifest = read(evaluation_source / "deployment-manifest.json")
    if manifest.get("version") != evaluation_source.name or set(manifest.get("files", {})) != SOURCE_FILES:
        raise ValueError("neighbor-margin evaluation source manifest differs")
    for name, expected in manifest["files"].items():
        if sha(evaluation_source / name) != expected:
            raise ValueError("neighbor-margin evaluation source differs")
    supervisor_path = evaluation_source / "supervise_neighbor_margin_evaluation_v1.py"
    spec = importlib.util.spec_from_file_location("hybrid_eval_supervisor", supervisor_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import neighbor-margin evaluation supervisor")
    supervisor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(supervisor)
    bindings = supervisor.verify_sources()
    evaluator = supervisor.evaluator_module()
    training = supervisor.verify_completed_training(evaluator)
    audit_path = root / "neighbor-margin-evaluation-v1/independent-development-validation.json"
    audit = read(audit_path)
    development = root / "neighbor-margin-evaluation-v1/development"
    selection_path = development / "selection.json"
    cases_path = development / "paired-cases.json"
    rows_path = development / "paired-rows.jsonl"
    selection = read(selection_path)
    if (
        audit.get("protocol_valid") is not True
        or audit.get("scientific_acceptance_passed") is not False
        or audit.get("campaign") != "neighbor-margin-evaluation-v1"
        or audit.get("raw_rows") != 3840 or audit.get("cases") != 256
        or audit.get("selection_sha256") != sha(selection_path)
        or audit.get("paired_cases_sha256") != sha(cases_path)
        or audit.get("paired_rows_sha256") != sha(rows_path)
        or audit.get("candidate_train_done_sha256") != training["train_done_sha256"]
        or selection.get("step") != 64
        or selection.get("checkpoint_sha256") != CHECKPOINT_SHA256
        or audit.get("selected_checkpoint_sha256") != CHECKPOINT_SHA256
        or (root / "neighbor-margin-evaluation-v1/final").exists()
    ):
        raise ValueError("complete independently rejected neighbor-margin development audit differs")
    checkpoint = Path(selection["checkpoint"])
    if checkpoint != root / "neighbor-margin-v1/train/checkpoints/step-00064.pt":
        raise ValueError("selected checkpoint path differs")
    if sha(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("selected checkpoint payload differs")
    cases, raw_rows = read(cases_path), jsonl(rows_path)
    if not isinstance(cases, list) or len(cases) != 256:
        raise ValueError("frozen paired cases differ")
    references = reference_index(cases, raw_rows)
    provenance = {
        **bindings, "training": training, "independent_audit_sha256": sha(audit_path),
        "selection_sha256": sha(selection_path), "paired_cases_sha256": sha(cases_path),
        "paired_rows_sha256": sha(rows_path), "checkpoint_sha256": CHECKPOINT_SHA256,
    }
    return evaluator, selection, cases, references, provenance


def configure(torch: Any, seed: int) -> dict[str, Any]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3":
        raise ValueError("diagnostic requires exactly CUDA devices 0,1,2,3")
    for name in ("CUBLAS_WORKSPACE_CONFIG", "CUDA_LAUNCH_BLOCKING", "NVIDIA_TF32_OVERRIDE"):
        if name in os.environ:
            raise ValueError("unexpected numerical override: " + name)
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    return {"seed": seed, "torch_num_threads": 8, "grad_enabled": False,
            "float32_matmul_precision": "highest",
            "cuda_matmul_allow_tf32": False, "cuda_visible_devices": "0,1,2,3"}


def run(root: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError("hybrid diagnostic output already exists")
    evaluator, selection, cases, references, provenance = verify_inputs(root)
    output.mkdir()
    write_new(output / "provenance.json", {
        "schema_version": "scale72-neighbor-kv-hybrid-diagnostic/v2",
        "diagnostic_only": True, "quality_or_speed_claim": False,
        "final_data_used": False, "request_count": 2048,
        "contexts": list(CONTEXTS), "arms": list(ARMS), **provenance,
    })
    completed = 0
    sparse_runtime = runtime = None
    try:
        scale72, _, _ = evaluator.production(root)
        prefill = importlib.import_module(
            "router.research.real_kv_transfer.cross_family_prefill"
        )
        import torch
        numerical = configure(torch, int(read(root / "neighbor-margin-v1/config.json")["seed"]))
        config = read(root / "neighbor-margin-v1/config.json")
        args = evaluator._args(config, root / "campaign-v13")
        state = evaluator._load_checkpoint(torch, Path(selection["checkpoint"]), 64, config)
        runtime = scale72._load_runtime(args, checkpoint_state=state)
        placement = scale72._runtime_placement(runtime)
        source_fp, target_fp, renderer_fp = scale72._fingerprints(args.source, args.target)
        sparse_runtime = scale72.OptimizedSerialRuntime(
            runtime, scale72.SERIAL_VARIANTS["optimized_sparse_bf16_chunk8"],
            source_fingerprint=source_fp, target_fingerprint=target_fp,
            renderer_version=renderer_fp,
        )
        rows_path = output / "rows.jsonl"
        for case in cases:
            for context in CONTEXTS:
                prefix = case["prefix"] if context == "original" else case["wrong_prefix"]
                expected = case["answer"] if context == "original" else case["wrong_answer"]
                native_output = runtime.target(
                    input_ids=runtime.target_ids(prefix), use_cache=True, logits_to_keep=1
                )
                native_cache = native_output.past_key_values
                capture = sparse_runtime.capture_source(prefix, instrument=False)
                prediction = sparse_runtime.predict_content(capture.features)
                mapped_cache = sparse_runtime.build_cache_from_prediction(prediction)
                geometry = validate_cache_pair(native_cache, mapped_cache)
                for arm in ARMS:
                    key_source, value_source = arm_sources(arm)
                    legacy = hybrid_legacy_cache(
                        native_cache, mapped_cache,
                        key_source=key_source, value_source=value_source,
                    )
                    dynamic = prefill.dynamic(legacy)
                    del legacy
                    decoded = decode_from_cache(runtime, dynamic, case["suffix"], expected)
                    reference_kind = "native" if arm == "native_k_native_v" else (
                        "mapped" if arm == "mapped_k_mapped_v" else None
                    )
                    reference = references.get((case["id"], context, reference_kind))
                    parity = None if reference is None else (
                        tuple(decoded["generated_ids"]) == reference[0]
                        and decoded["terminated"] is reference[1]
                    )
                    if reference is not None and parity is not True:
                        raise ValueError(
                            f"unmixed cache parity differs: {case['id']} {context} {arm}"
                        )
                    row = {
                        "case": case["id"], "bucket": int(case["bucket"]),
                        "context": context, "arm": arm,
                        "key_source": key_source, "value_source": value_source,
                        "reference_kind": reference_kind, "reference_parity": parity,
                        "cache_geometry": geometry, **decoded,
                    }
                    append(rows_path, row)
                    completed += 1
                    del dynamic
                del prediction, capture, mapped_cache, native_cache, native_output
                gc.collect()
                torch.cuda.empty_cache()
        rows = jsonl(rows_path)
        result = {
            "schema_version": "scale72-neighbor-kv-hybrid-diagnostic/v2",
            "status": "complete", "requests": completed,
            "rows_sha256": sha(rows_path), "summary": summarize(rows, cases),
            "placement": placement, "numerical_policy": numerical,
            "unmixed_reference_parity_required": True,
            "diagnostic_only": True, "general_language_claim": False,
            "serving_speed_claim": False, "final_data_used": False,
            "script_sha256": sha(Path(__file__)),
        }
        write_new(output / "DONE.json", result)
    except Exception as exc:
        write_new(output / "ERROR.json", {
            "schema_version": "scale72-neighbor-kv-hybrid-diagnostic/v2",
            "status": "failed", "completed_requests": completed,
            "error_type": type(exc).__name__, "error": str(exc),
            "traceback": traceback.format_exc(), "partial_rows_preserved": True,
            "script_sha256": sha(Path(__file__)),
        })
        raise
    finally:
        if sparse_runtime is not None:
            sparse_runtime.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    run(args.root.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
