"""Fixed full-prefill early-layer paired-K/V diagnostic; no serving-speed claim."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
SOURCE_NAME = "early-layer-paired-src-v1"
OUTPUT_NAME = "early-layer-paired-v1"
SCHEMA = "scale72-early-layer-paired-diagnostic/v1"
EVALUATION = "hardest-record-color-evaluation-v1"
EVALUATION_SOURCE = "hardest-record-color-evaluation-src-v1"
TRAINING = "hardest-record-color-v1"
CHECKPOINT_SHA256 = "e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425"
AUDIT_SHA256 = "47626d45e6eabca058f2c4ceeb00d4b234bd7cb6bb462483ed1bee6b0bd4c9da"
POLICY_SHA256 = "8a480c0423e3a7f244f47a9cbb08f36fa9a15f5c7ca6285801198d772c1a62d0"
PLAN_SHA256 = "d37b92f8bff988fa1451528881d5a8e766dc76d802c6a7e70084df36def5f255"
EVALUATION_MANIFEST_SHA256 = "2b2f9ef460d4079dba3d3e00022e81bbab71ee4ba6c2f453e19c7e9c199ed06f"
EVALUATION_FILES = {
    "evaluate_hardest_record_color_v1.py": "0922941fc74e9e4af4b0099189bdfe4f567e53ec9c50971bdefeacca8d4ad608",
    "supervise_hardest_record_color_evaluation_v1.py": "045ee57cc83ef03a39fcf37701ccb1cd2c80b99c6e3bfc657e5965c9c890eaf3",
}
SOURCE_FILES = {
    "diagnostic_early_layer_paired_v1.py", "supervise_early_layer_paired_v1.py",
    "policy.json", "dev-next-iteration-analysis-v14.md",
    "independent-development-validation.json",
}
LENGTHS = (1024, 2048, 4096, 8192)
CONTEXTS = ("original", "swapped")
ARMS = ("native", "mapped", "early20", "early20_source_zero", "early20_only")
SWAP_ARM = "native_original_mapped_swapped"
SWAP_CONTEXT = "source_only_swap"
LAYERS = 80
EARLY_LAYERS = 20
REQUESTS = 2816


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_new(path: Path, value: Any) -> None:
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
    """Validate actual rotated Qwen cache geometry, including every layer device."""
    left, right = cache_pairs(native), cache_pairs(mapped)
    if len(left) != LAYERS or len(right) != LAYERS:
        raise ValueError("cache must contain exactly 80 layers")
    shape = tuple(left[0][0].shape)
    if len(shape) != 4 or shape[0] != 1 or shape[1] != 8 or shape[2] <= 0 or shape[3] != 128:
        raise ValueError("cache batch/head/token/head-dimension geometry differs")
    devices = []
    for index, (native_pair, mapped_pair) in enumerate(zip(left, right, strict=True)):
        if len(native_pair) != 2 or len(mapped_pair) != 2:
            raise ValueError("cache layer must contain K and V")
        tensors = (*native_pair, *mapped_pair)
        if any(tuple(tensor.shape) != shape for tensor in tensors):
            raise ValueError(f"cache shape differs at layer {index}")
        if any(str(tensor.dtype) != "torch.bfloat16" for tensor in tensors):
            raise ValueError(f"cache dtype differs at layer {index}")
        if any(tensor.device != native_pair[0].device for tensor in tensors):
            raise ValueError(f"cache device differs at layer {index}")
        if any(not bool(tensor.isfinite().all()) for tensor in tensors):
            raise FloatingPointError(f"nonfinite cache at layer {index}")
        devices.append(str(native_pair[0].device))
    return {"layers": LAYERS, "tokens": shape[2], "key_shape": list(shape),
            "value_shape": list(shape), "dtype": "torch.bfloat16", "layer_devices": devices}


def select_cache_pairs(native: Any, mapped: Any, zero_source: Any, arm: str,
                       original_early: Any = None) -> tuple[tuple[Any, Any], ...]:
    """Select read-only pairs; production dynamic() performs the independent clone."""
    import torch
    native_pairs, mapped_pairs = cache_pairs(native), cache_pairs(mapped)
    if arm == "native":
        return native_pairs
    if arm == "mapped":
        return mapped_pairs
    if arm == "early20":
        return native_pairs[:EARLY_LAYERS] + mapped_pairs[EARLY_LAYERS:]
    if arm == "early20_source_zero":
        return native_pairs[:EARLY_LAYERS] + cache_pairs(zero_source)[EARLY_LAYERS:]
    if arm == "early20_only":
        return native_pairs[:EARLY_LAYERS] + tuple(
            (torch.zeros_like(key), torch.zeros_like(value))
            for key, value in mapped_pairs[EARLY_LAYERS:]
        )
    if arm == SWAP_ARM:
        if original_early is None or len(original_early) != EARLY_LAYERS:
            raise ValueError("source-only swap requires exactly 20 original native pairs")
        result = tuple(original_early) + mapped_pairs[EARLY_LAYERS:]
        validate_cache_pair(native, result)
        return result
    raise ValueError("unknown diagnostic arm")


def mapped_cache(sparse_runtime: Any, features: Any, *, source_zero: bool) -> Any:
    # Both flags matter if a runtime ever normalizes target keys. The frozen base
    # has normalize_target_keys=False, matching the production control adapter.
    prediction = sparse_runtime.predict_content(features, source_zero=source_zero)
    return sparse_runtime.build_cache_from_prediction(prediction, source_zero=source_zero)


def case_buckets(cases: list[dict[str, Any]]) -> dict[str, int]:
    result = {case["id"]: case["bucket"] for case in cases}
    if (len(cases) != 256 or len(result) != 256
            or any(not isinstance(key, str) or not key for key in result)
            or any(type(value) is not int or value not in LENGTHS for value in result.values())
            or Counter(result.values()) != Counter({length: 64 for length in LENGTHS})):
        raise ValueError("frozen cases must be 256 unique IDs, 64 per length")
    return result


def reference_index(cases: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[Any, Any]:
    buckets = case_buckets(cases)
    expected_arms = {"native": 3, "sparse": 3, "dense": 3, "split_native": 1,
                     "wrong_native": 1, "wrong_source": 1, "source_zero": 1,
                     "target_zero": 1, "no_context": 1}
    expected_keys = {(case, arm, repeat) for case in buckets
                     for arm, count in expected_arms.items() for repeat in range(count)}
    indexed = {}
    for row in rows:
        case_id = row.get("case")
        if not isinstance(case_id, str) or case_id not in buckets:
            raise ValueError("reference case differs")
        key = (case_id, row.get("arm"), row.get("repeat"))
        if (type(row.get("repeat")) is not int or key not in expected_keys or key in indexed
                or type(row.get("bucket")) is not int or row["bucket"] != buckets[case_id]
                or row.get("checkpoint_sha256") != CHECKPOINT_SHA256):
            raise ValueError("reference product/geometry/checkpoint differs")
        indexed[key] = row
    if set(indexed) != expected_keys:
        raise ValueError("reference product is incomplete")
    result = {}
    for case in cases:
        def behavior(arm: str) -> tuple[tuple[int, ...], bool]:
            items = [indexed[(case["id"], arm, repeat)] for repeat in range(expected_arms[arm])]
            for item in items:
                if (not isinstance(item.get("generated_ids"), list)
                        or any(type(token) is not int or token < 0 for token in item["generated_ids"])
                        or type(item.get("terminated")) is not bool):
                    raise ValueError("reference output is malformed")
            values = {(tuple(item["generated_ids"]), item["terminated"]) for item in items}
            if len(values) != 1:
                raise ValueError("reference output drift across repeats")
            return next(iter(values))
        native = behavior("native")
        if native != behavior("split_native"):
            raise ValueError("native and split-native reference drift")
        for context, native_arm, mapped_arm in (
                ("original", "native", "sparse"), ("swapped", "wrong_native", "wrong_source")):
            result[(case["id"], context, "native")] = behavior(native_arm)
            result[(case["id"], context, "mapped")] = behavior(mapped_arm)
    return result


def decode_from_cache(runtime: Any, cache: Any, suffix: str,
                      original_answer: str, swapped_answer: str) -> dict[str, Any]:
    """Preserve the old greedy decoder; score both labels from the same first logit."""
    import torch
    ids = runtime.target_ids(suffix)
    prefix_tokens = int(cache_pairs(cache)[0][0].shape[-2])
    forward_lengths = [int(ids.shape[-1])]
    result = runtime.target(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    first = result.logits[:, -1].float()
    if not bool(torch.isfinite(first).all()):
        raise FloatingPointError("first-token logits are nonfinite")
    log_probs = first.log_softmax(-1)
    nll = {}
    for name, expected in (("original", original_answer), ("swapped", swapped_answer)):
        answer_ids = runtime.target_tokenizer.encode(expected, add_special_tokens=False)
        if len(answer_ids) != 1:
            raise ValueError("frozen answer must tokenize to exactly one token")
        nll[name] = float(-log_probs[0, answer_ids[0]].item())
        if not math.isfinite(nll[name]):
            raise FloatingPointError("expected answer likelihood is nonfinite")
    first_result_tokens = int(cache_pairs(result.past_key_values)[0][0].shape[-2])
    eos = runtime.target.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    if not eos_ids or any(type(token) is not int for token in eos_ids):
        raise ValueError("target EOS configuration differs")
    generated = []
    terminal_eos_id = None
    for token_index in range(8):
        token = result.logits[:, -1].argmax(-1)
        token_id = int(token)
        if token_id in eos_ids:
            terminal_eos_id = token_id
            break
        generated.append(token_id)
        if token_index == 7:
            break
        forward_lengths.append(1)
        result = runtime.target(input_ids=token[:, None], past_key_values=result.past_key_values,
                                use_cache=True, logits_to_keep=1)
        if not bool(torch.isfinite(result.logits).all()):
            raise FloatingPointError("decode logits are nonfinite")
    final_tokens = int(cache_pairs(result.past_key_values)[0][0].shape[-2])
    if (first_result_tokens != prefix_tokens + forward_lengths[0]
            or final_tokens != prefix_tokens + sum(forward_lengths)):
        raise ValueError("suffix/decode cache growth differs")
    answer = runtime.target_tokenizer.decode(generated, skip_special_tokens=True).strip()
    terminated = terminal_eos_id is not None
    return {
        "generated_ids": generated, "terminated": terminated, "answer": answer,
        "terminal_eos_id": terminal_eos_id, "first_token_id": int(first.argmax(-1)),
        "original_correct": terminated and normalized(answer) == normalized(original_answer),
        "swapped_correct": terminated and normalized(answer) == normalized(swapped_answer),
        "original_first_token_nll": nll["original"], "swapped_first_token_nll": nll["swapped"],
        "first_logits_sha256": hashlib.sha256(first.cpu().contiguous().numpy().tobytes()).hexdigest(),
        "finite_logits": True, "prefix_cache_tokens": prefix_tokens,
        "suffix_tokens": forward_lengths[0], "first_result_cache_tokens": first_result_tokens,
        "final_cache_tokens": final_tokens, "target_forward_lengths": forward_lengths,
    }


def summarize(rows: list[dict[str, Any]], cases: list[dict[str, Any]]) -> dict[str, Any]:
    buckets = case_buckets(cases)
    expected = {(case, context, arm) for case in buckets for context in CONTEXTS for arm in ARMS}
    expected |= {(case, SWAP_CONTEXT, SWAP_ARM) for case in buckets}
    if len(rows) != REQUESTS:
        raise ValueError("diagnostic request count differs")
    indexed = {}
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        case_id = row.get("case")
        if not isinstance(case_id, str) or case_id not in buckets:
            raise ValueError("diagnostic case differs")
        key = (case_id, row.get("context"), row.get("arm"))
        if (key not in expected or key in indexed or type(row.get("bucket")) is not int
                or row["bucket"] != buckets[case_id]):
            raise ValueError("duplicate or invalid diagnostic case/context/arm product")
        for field in ("correct", "original_correct", "swapped_correct", "finite_logits"):
            if type(row.get(field)) is not bool:
                raise ValueError("diagnostic boolean field differs: " + field)
        if row["finite_logits"] is not True:
            raise ValueError("nonfinite diagnostic row")
        if row["arm"] in {"native", "mapped"} and row.get("reference_parity") is not True:
            raise ValueError("unmixed reference parity differs")
        indexed[key] = row
        group = groups[f'{row["bucket"]}/{row["context"]}/{row["arm"]}']
        group.update(requests=1, correct=int(row["correct"]),
                     original_correct=int(row["original_correct"]), swapped_correct=int(row["swapped_correct"]))
    if set(indexed) != expected or any(value["requests"] != 64 for value in groups.values()):
        raise ValueError("diagnostic frozen product is incomplete")
    outcomes: dict[str, dict[str, int]] = {}
    for bucket in LENGTHS:
        for context in CONTEXTS:
            for arm in ARMS[2:]:
                counts: Counter[str] = Counter({name: 0 for name in (
                    "requests", "mapped_failures", "mapped_successes", "rescues", "regressions",
                    "native_correct_mapped_failures", "native_correct_rescues", "native_incorrect_requests")})
                for case, length in buckets.items():
                    if length != bucket:
                        continue
                    native = indexed[(case, context, "native")]["correct"]
                    mapped = indexed[(case, context, "mapped")]["correct"]
                    hybrid = indexed[(case, context, arm)]["correct"]
                    counts.update(requests=1, mapped_failures=int(not mapped), mapped_successes=int(mapped),
                                  rescues=int(not mapped and hybrid), regressions=int(mapped and not hybrid),
                                  native_correct_mapped_failures=int(native and not mapped),
                                  native_correct_rescues=int(native and not mapped and hybrid),
                                  native_incorrect_requests=int(not native))
                outcomes[f"{bucket}/{context}/{arm}"] = dict(counts)
    return {"groups": {key: dict(value) for key, value in sorted(groups.items())},
            "mapped_baseline_outcomes": outcomes, "complete_unique_product": True}


def verify_policy(root: Path) -> tuple[dict[str, Any], dict[str, str]]:
    source = root / SOURCE_NAME
    if sha(source / "policy.json") != POLICY_SHA256:
        raise ValueError("frozen diagnostic policy differs")
    policy = read(source / "policy.json")
    expected = {"campaign": OUTPUT_NAME, "source_version": SOURCE_NAME, "requests": REQUESTS,
                "context_arms": list(ARMS), "contexts": list(CONTEXTS), "source_only_swap_arm": SWAP_ARM,
                "selected_step": 96, "checkpoint_sha256": CHECKPOINT_SHA256,
                "independent_audit_sha256": AUDIT_SHA256, "early_native_layers": EARLY_LAYERS,
                "target_layers": LAYERS, "development_only": True, "training": False,
                "final_data_access": False, "serving_speed_claim": False, "partial_native_prefill": False}
    if any(type(policy.get(key)) is not type(value) or policy[key] != value for key, value in expected.items()):
        raise ValueError("diagnostic policy contract differs")
    manifest = read(source / "deployment-manifest.json")
    if manifest.get("version") != SOURCE_NAME or set(manifest.get("files", {})) != SOURCE_FILES:
        raise ValueError("diagnostic source manifest differs")
    bindings = {f"{SOURCE_NAME}/deployment-manifest.json": sha(source / "deployment-manifest.json")}
    bindings.update({f"{SOURCE_NAME}/{name}": digest for name, digest in manifest["files"].items()})
    for relative, digest in policy["input_sha256"].items():
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("invalid diagnostic input binding")
        bindings[relative] = digest
    bindings[f"{SOURCE_NAME}/dev-next-iteration-analysis-v14.md"] = PLAN_SHA256
    bindings[f"{SOURCE_NAME}/independent-development-validation.json"] = AUDIT_SHA256
    bindings[f"{EVALUATION}/independent-development-validation.json"] = AUDIT_SHA256
    bindings[f"{EVALUATION_SOURCE}/deployment-manifest.json"] = EVALUATION_MANIFEST_SHA256
    bindings.update({f"{EVALUATION_SOURCE}/{name}": digest for name, digest in EVALUATION_FILES.items()})
    for relative, digest in bindings.items():
        if sha(root / relative) != digest:
            raise ValueError("immutable input/source differs: " + relative)
    return policy, bindings


def require_no_final(root: Path) -> None:
    paths = [root / EVALUATION / "final"] + [root / f"{EVALUATION}-final{suffix}" for suffix in (
        "-supervisor.json", "-FAILED.json", "-exit.json", "-worker.log", "-RESERVED.json",
    )]
    if any(path.exists() for path in paths):
        raise ValueError("final attempt must remain absent")


def verify_inputs(root: Path) -> tuple[Any, Any, list[dict[str, Any]], dict[Any, Any], dict[str, Any]]:
    policy, files = verify_policy(root)  # Verify executable bytes before importing them.
    require_no_final(root)
    source = root / EVALUATION_SOURCE
    manifest = read(source / "deployment-manifest.json")
    if manifest.get("version") != EVALUATION_SOURCE or manifest.get("files") != EVALUATION_FILES:
        raise ValueError("frozen evaluator manifest differs")
    path = source / "supervise_hardest_record_color_evaluation_v1.py"
    spec = importlib.util.spec_from_file_location("early_layer_verified_evaluation_supervisor", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load verified evaluation supervisor")
    supervisor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(supervisor)
    bindings = supervisor.verify_sources()
    evaluator = supervisor.evaluator_module()
    training = supervisor.verify_completed_training(evaluator)
    stage = root / EVALUATION / "development"
    audit = read(root / EVALUATION / "independent-development-validation.json")
    selection = read(stage / "selection.json")
    gates = audit.get("acceptance_gates", {})
    if (audit.get("protocol_valid") is not True or audit.get("scientific_acceptance_passed") is not False
            or audit.get("campaign") != EVALUATION or audit.get("raw_rows") != 3840
            or audit.get("cases") != 256 or len(gates) != 79
            or any(type(value) is not bool for value in gates.values()) or sum(gates.values()) != 75
            or audit.get("selection_sha256") != sha(stage / "selection.json")
            or audit.get("paired_cases_sha256") != sha(stage / "paired-cases.json")
            or audit.get("paired_rows_sha256") != sha(stage / "paired-rows.jsonl")
            or audit.get("candidate_train_done_sha256") != training["train_done_sha256"]
            or selection.get("step") != 96 or selection.get("checkpoint_sha256") != CHECKPOINT_SHA256
            or audit.get("selected_checkpoint_sha256") != CHECKPOINT_SHA256):
        raise ValueError("completed independently rejected development evidence differs")
    checkpoint = root / TRAINING / "train/checkpoints/step-00096.pt"
    if Path(selection["checkpoint"]) != checkpoint or sha(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("selected checkpoint path/payload differs")
    cases = read(stage / "paired-cases.json")
    references = reference_index(cases, jsonl(stage / "paired-rows.jsonl"))
    files[str(checkpoint.relative_to(root))] = CHECKPOINT_SHA256
    for version in ("src-v10", "hardest-record-color-src-v1"):
        manifest_path = root / version / "deployment-manifest.json"
        files[f"{version}/deployment-manifest.json"] = sha(manifest_path)
        files.update({f"{version}/{name}": digest for name, digest in read(manifest_path)["files"].items()})
    provenance = {**bindings, "training": training, "bound_files_sha256": files,
                  "policy_sha256": POLICY_SHA256, "plan_sha256": PLAN_SHA256,
                  "independent_audit_sha256": AUDIT_SHA256, "checkpoint_sha256": CHECKPOINT_SHA256,
                  "selection_sha256": audit["selection_sha256"],
                  "paired_cases_sha256": audit["paired_cases_sha256"],
                  "paired_rows_sha256": audit["paired_rows_sha256"], "policy": policy}
    return evaluator, selection, cases, references, provenance


def require_inherited_lock(root: Path) -> None:
    value = os.environ.get("EARLY_LAYER_PAIRED_LOCK_FD", "")
    if not value.isdecimal():
        raise RuntimeError("inherited campaign lock FD is required")
    descriptor = int(value)
    actual, expected = os.fstat(descriptor), (root / "h100-campaign.lock").stat()
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
        raise RuntimeError("inherited lock is not the campaign lock")
    with (root / "h100-campaign.lock").open("a+") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            raise RuntimeError("campaign lock was not held before child admission")
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)


def write_decoded_row(output: Path, case: dict[str, Any], context: str, arm: str,
                      decoded: dict[str, Any], geometry: dict[str, Any], references: dict[Any, Any]) -> None:
    reference = references.get((case["id"], context, arm)) if arm in {"native", "mapped"} else None
    parity = None if reference is None else (
        tuple(decoded["generated_ids"]) == reference[0] and decoded["terminated"] is reference[1])
    active = "swapped" if context == "swapped" else "original"
    row = {"schema_version": SCHEMA, "case": case["id"], "bucket": case["bucket"],
           "context": context, "arm": arm, "gold": case["answer"],
           "counterfactual_gold": case["wrong_answer"],
           "counterfactual_answer_changed": normalized(case["answer"]) != normalized(case["wrong_answer"]),
           "native_layers": LAYERS if arm == "native" else 0 if arm == "mapped" else EARLY_LAYERS,
           "source_features_zeroed": arm == "early20_source_zero",
           "upper_target_cache_zeroed": arm == "early20_only", "partial_native_prefill": False,
           "reference_kind": arm if reference is not None else None, "reference_parity": parity,
           "cache_geometry": geometry, "checkpoint_sha256": CHECKPOINT_SHA256, **decoded,
           "correct": decoded[f"{active}_correct"],
           "expected_first_token_nll": decoded[f"{active}_first_token_nll"]}
    append(output / "rows.jsonl", row)  # Preserve the actual drifting output before refusing.
    if arm in {"native", "mapped"} and parity is not True:
        raise ValueError(f"unmixed reference parity differs: {case['id']} {context} {arm}")


def run(root: Path, output: Path) -> None:
    if root != ROOT or output != ROOT / OUTPUT_NAME or Path(__file__).resolve().parent != ROOT / SOURCE_NAME:
        raise ValueError("diagnostic requires canonical original-host source/output paths")
    require_inherited_lock(root)
    if output.exists():
        raise FileExistsError("diagnostic output already exists")
    evaluator, selection, cases, references, provenance = verify_inputs(root)
    output.mkdir()
    sparse_runtime = None
    try:
        write_new(output / "provenance.json", {
            "schema_version": SCHEMA, "diagnostic_only": True, "serving_speed_claim": False,
            "final_data_used": False, "partial_native_prefill": False, "request_count": REQUESTS,
            "contexts": list(CONTEXTS), "arms": list(ARMS), "source_only_swap_arm": SWAP_ARM,
            "early_native_layers": EARLY_LAYERS, "target_layers": LAYERS, **provenance,
        })
        scale72, _, _ = evaluator.production(root)
        prefill = importlib.import_module("router.research.real_kv_transfer.cross_family_prefill")
        expected_prefill = root / "src-v10/research/router/research/real_kv_transfer/cross_family_prefill.py"
        prefill_file = getattr(prefill, "__file__", None)
        if not isinstance(prefill_file, str) or Path(prefill_file).resolve() != expected_prefill:
            raise ValueError("cache helpers did not resolve to immutable src-v10")
        import torch
        config = read(root / TRAINING / "config.json")
        numerical = evaluator._configure(torch, int(config["seed"]))
        args = evaluator._args(config, root / "campaign-v13")
        state = evaluator._load_checkpoint(torch, Path(selection["checkpoint"]), 96, config)
        runtime = scale72._load_runtime(args, checkpoint_state=state)
        del state
        runtime.mapper.eval().requires_grad_(False)
        if runtime.normalize_target_keys is not False:
            raise ValueError("frozen cache normalization policy differs")
        placement = scale72._runtime_placement(runtime)
        source_fp, target_fp, renderer_fp = scale72._fingerprints(args.source, args.target)
        sparse_runtime = scale72.OptimizedSerialRuntime(
            runtime, scale72.SERIAL_VARIANTS["optimized_sparse_bf16_chunk8"],
            source_fingerprint=source_fp, target_fingerprint=target_fp, renderer_version=renderer_fp,
        )
        numerical.update(inference_mode=True, grad_enabled=False)
        with torch.inference_mode():
            for case in cases:
                original_early = None
                for context in CONTEXTS:
                    prefix = case["prefix"] if context == "original" else case["wrong_prefix"]
                    native_output = runtime.target(input_ids=runtime.target_ids(prefix),
                                                   use_cache=True, logits_to_keep=1)
                    native_cache = native_output.past_key_values
                    del native_output
                    sparse_runtime.preprocessor.clear()
                    capture = sparse_runtime.capture_source(prefix, instrument=False)
                    mapped = mapped_cache(sparse_runtime, capture.features, source_zero=False)
                    zero_source = mapped_cache(sparse_runtime, capture.features, source_zero=True)
                    geometry = validate_cache_pair(native_cache, mapped)
                    validate_cache_pair(native_cache, zero_source)
                    expected_devices = placement["target_layer_devices"]
                    if geometry["layer_devices"] != expected_devices or geometry["tokens"] != capture.target_tokens:
                        raise ValueError("runtime cache token/device placement differs")
                    del capture
                    if context == "original":
                        # Retain only these 20 immutable tensors across contexts; the
                        # remaining original native/mapped/zero-source caches are released.
                        original_early = cache_pairs(native_cache)[:EARLY_LAYERS]
                    for arm in ARMS + ((SWAP_ARM,) if context == "swapped" else ()):
                        chosen = select_cache_pairs(native_cache, mapped, zero_source, arm, original_early)
                        selected_geometry = validate_cache_pair(native_cache, chosen)
                        independent = prefill.dynamic(chosen)
                        del chosen
                        decoded = decode_from_cache(runtime, independent, case["suffix"],
                                                    case["answer"], case["wrong_answer"])
                        del independent
                        write_decoded_row(output, case, SWAP_CONTEXT if arm == SWAP_ARM else context,
                                          arm, decoded, selected_geometry, references)
                    del native_cache, mapped, zero_source
                    gc.collect()
                    torch.cuda.empty_cache()
                del original_early
        for relative, digest in provenance["bound_files_sha256"].items():
            if sha(root / relative) != digest:
                raise ValueError("bound input/source changed during diagnostic: " + relative)
        require_no_final(root)
        rows = jsonl(output / "rows.jsonl")
        write_new(output / "DONE.json", {
            "schema_version": SCHEMA, "status": "complete", "requests": len(rows),
            "rows_sha256": sha(output / "rows.jsonl"),
            "provenance_sha256": sha(output / "provenance.json"), "summary": summarize(rows, cases),
            "placement": placement, "numerical_policy": numerical,
            "unmixed_reference_parity_required": True, "diagnostic_only": True,
            "general_language_claim": False, "serving_speed_claim": False,
            "partial_native_prefill": False, "final_data_used": False, "script_sha256": sha(Path(__file__)),
        })
    except Exception as exc:
        rows_path = output / "rows.jsonl"
        write_new(output / "ERROR.json", {
            "schema_version": SCHEMA, "status": "failed",
            "completed_requests": len(jsonl(rows_path)) if rows_path.exists() else 0,
            "error_type": type(exc).__name__, "error": str(exc), "partial_rows_preserved": True,
            "script_sha256": sha(Path(__file__)),
        })
        raise
    finally:
        if sparse_runtime is not None:
            sparse_runtime.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / OUTPUT_NAME)
    args = parser.parse_args(argv)
    run(args.root.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
