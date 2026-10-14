#!/usr/bin/env python3
"""Qualify post-cache attention recomputation against the frozen standard-SDPA reference.

Random tiny models only. Previous qualification and capacity outcomes remain
unchanged. This one-step proof does not establish public-model capacity.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import gc
import hashlib
import math
import os
from pathlib import Path
import sys
import time
from types import MethodType
from typing import Any, Callable, Iterator

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gpu_parity_smoke as _bootstrap  # noqa: E402,F401
import attention_recompute_v1 as attention  # noqa: E402
import canonical_qualification_runner_v2 as qualified  # noqa: E402
import diagnose_sdpa_checkpoint_v1 as attention_diagnostic  # noqa: E402
import long_context_runtime_v3 as runtime  # noqa: E402
import run_public_capacity_v2 as capacity  # noqa: E402
import torch  # noqa: E402

legacy, original, diagnostic, training = qualified.legacy, qualified.original, qualified.diagnostic, qualified.training
sha, hash_json, read = qualified.sha, qualified.hash_json, qualified.read
reference_prediction, reference_update = qualified.reference_prediction, qualified.reference_update
cache_checks_pass = qualified.cache_checks_pass
SCHEMA = "long-context-canonical-qualification/v3"
STATUS = "qualified_attention_recompute_one_step_numerically"
POLICY_PATH = HERE / "canonical_qualification_policy_v3.json"
POLICY_SHA256 = "0680967e52cbaad281b2fcd7861a17f8652cb3645cc378ff095c2874307f2498"
BLOCK_TOKENS = 1024
QUALIFICATION_CONFIGS = capacity.QUALIFICATION_CONFIGS
FLAGS = {**qualified.FLAGS, "attention_recompute_only_change": True,
    "qualified_v2_preserved": True, "capacity_v2_failure_preserved": True,
    "public_model_capacity_claimed": False, "reference_uses_standard_sdpa": True}


def load_policy(path: Path = POLICY_PATH) -> dict[str, Any]:
    if sha(path) != POLICY_SHA256:
        raise ValueError("attention qualification prospective policy hash differs")
    policy = read(path)
    previous = qualified.load_policy()
    for key in ("canonical_block", "objective", "qualification", "predeclared_seeds",
                "predeclared_prefix_token_sets", "predeclared_chunk_sizes", "reference_subgradient",
                "legacy_failure", "prior_canonical_failure", "method_amendment_sha256"):
        if hash_json(policy.get(key)) != hash_json(previous[key]):
            raise ValueError("v3 changed the frozen numerical matrix, objective or thresholds")
    if (policy.get("schema_version") != "long-context-canonical-qualification-policy/v3"
            or policy.get("configuration_count") != 12 or len(legacy.matrix(policy)) != 12
            or policy.get("attention_method") != {
                "alias": "sdpa_recompute_kv", "reference": "standard sdpa", "use_reentrant": False,
                "boundary": "attention-interface-after-cache-update", "mask": "identical SDPA mask callable",
                "dropout": 0.0, "source_attention": "sdpa"}):
        raise ValueError("v3 attention method or matrix differs")
    return policy


def source_index(policy: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Verify imported origins, not merely similarly named files in the bundle."""
    sources = capacity.source_index()
    if capacity._source_digests(sources) != policy["previous_source_sha256"]:
        raise ValueError("frozen qualification/capacity dependency closure changed")
    for module in (qualified, capacity, capacity.predecessor, capacity.preparation, capacity.cases_helper,
                   attention, runtime, attention_diagnostic):
        if not isinstance(module.__file__, str):
            raise ValueError("dependency lacks a concrete source origin")
        path = Path(module.__file__).resolve()
        expected = policy["method_source_sha256"].get(path.name, policy["previous_source_sha256"].get(path.name))
        if path != HERE / path.name or path.is_symlink() or sha(path) != expected:
            raise ValueError("attention qualification dependency source origin or bytes differ")
        sources[path.name] = {"path": str(path), "sha256": sha(path)}
    if runtime.ATTENTION_ALIAS != attention.ATTENTION_ALIAS:
        raise ValueError("runtime attention alias differs")
    for path in (Path(__file__).resolve(), POLICY_PATH):
        sources[path.name] = {"path": str(path), "sha256": sha(path)}
    return sources


def verify_artifacts(folder: Path, hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        path = folder / name
        if (Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink()
                or not path.is_file() or sha(path) != expected):
            raise ValueError("historical evidence artifact bytes differ")


def load_qualified_v2(path: Path, policy: dict[str, Any], old: dict[str, Any], prior: dict[str, Any]) -> dict[str, Any]:
    contract, folder = policy["qualified_v2"], path.parent
    if path.name != "DONE.json" or any((folder / name).exists() for name in ("FAILED.json", "PARTIAL.json")):
        raise ValueError("qualified v2 must remain a successful run")
    verify_artifacts(folder, contract["artifact_sha256"])
    done, result, reserved = (read(folder / name) for name in ("DONE.json", "RESULT.json", "RESERVED.json"))
    expected_names = {"DONE.json", "RESULT.json", "RESERVED.json"} | {f"reports/configuration-{i:02d}.json" for i in range(12)}
    if (set(contract["artifact_sha256"]) != expected_names or sha(path) != contract["done_sha256"]
            or done["result_sha256"] != sha(folder / "RESULT.json")
            or done["reservation_sha256"] != sha(folder / "RESERVED.json")
            or result["reservation_sha256"] != done["reservation_sha256"]
            or done["status"] != "qualified_canonical_one_step_numerically"
            or result["status"] != done["status"] or reserved["status"] != "reserved"
            or reserved["machine_sha256"] != original.MACHINE_SHA256
            or hash_json(reserved["policy"]) != hash_json(qualified.load_policy())):
        raise ValueError("qualified v2 terminal chain differs")
    expected_sources = qualified.source_index(qualified.load_policy())
    for value in (done, result, reserved):
        if (value.get("schema_version") != qualified.SCHEMA
                or value.get("policy_sha256") != qualified.POLICY_SHA256
                or any(value.get(key) is not flag for key, flag in qualified.FLAGS.items())
                or capacity._source_digests(value.get("source_sha256")) != capacity._source_digests(expected_sources)):
            raise ValueError("qualified v2 source, policy or scope differs")
    for key, binding in (("legacy_failure", old), ("prior_canonical_failure", prior)):
        if any(result.get(key, {}).get(name) != value for name, value in binding.items() if name != "failed_path"):
            raise ValueError("qualified v2 lost historical failed evidence")
    if any(result.get(key) != value for key, value in reserved.items() if key != "status"):
        raise ValueError("qualified v2 changed its reserved admission")
    records = result["matrix"]["records"]
    if (done.get("all_predeclared_configurations_passed") is not True
            or result["matrix"].get("all_predeclared_configurations_passed") is not True
            or len(records) != 12 or done["reports_sha256"] != result["reports_sha256"]):
        raise ValueError("qualified v2 matrix is incomplete")
    for index, (record, config) in enumerate(zip(records, legacy.matrix(policy), strict=True)):
        name = f"configuration-{index:02d}.json"
        stored = read(folder / "reports" / name)
        if (sha(folder / "reports" / name) != done["reports_sha256"][name]
                or stored.get("schema_version") != qualified.SCHEMA or stored["report"] != record
                or hash_json(record["config"]) != hash_json(config)
                or any(record.get(key) is not True for key in (
                    "gpu_fp32_mathematical_parity_passed", "bf16_fresh_full_control_passed",
                    "bf16_numerical_qualification_passed", "strict_capture_cache_checks_passed", "passed"))):
            raise ValueError("qualified v2 raw report binding differs")
        for precision in ("fp32", "bf16"):
            capacity._canonical_precision(record[precision], config, precision)
    times = [prior["finished"], reserved["started"], result["finished"], done["finished"]]
    if any(not capacity._finite_number(value) for value in times) or times != sorted(times):
        raise ValueError("qualified v2 chronology differs")
    return {"done_path": str(path.resolve()), "done_sha256": sha(path), "artifact_sha256": contract["artifact_sha256"],
        "source_sha256": reserved["source_sha256"], "finished": done["finished"],
        "configurations": 12, "all_predeclared_configurations_passed": True}


def load_capacity_failure(path: Path, policy: dict[str, Any], qualified_proof: dict[str, Any]) -> dict[str, Any]:
    contract, folder = policy["capacity_v2_failure"], path.parent
    if (path.name != "FAILED.json" or any((folder / name).exists() for name in ("DONE.json", "RESULT.json"))
            or any((folder / f"budget-{budget:05d}").exists() for budget in (49152, 65536))):
        raise ValueError("capacity v2 failure cannot become a completed capacity result")
    verify_artifacts(folder, contract["artifact_sha256"])
    failed, reserved = read(path), read(folder / "RESERVED.json")
    if (sha(path) != contract["failed_sha256"] or failed.get("schema_version") != capacity.SCHEMA
            or failed.get("status") != "failed" or failed.get("out_of_memory") is not True
            or failed.get("error_type") != "OutOfMemoryError"
            or failed.get("phase") != {"budget": 32768, "context": 0, "stage": "four_context_backward", "update": 2}
            or failed.get("reservation_sha256") != sha(folder / "RESERVED.json")
            or reserved.get("canonical_qualification", {}).get("done_sha256") != qualified_proof["done_sha256"]
            or any(failed.get(key) is not value for key, value in capacity.CAPACITY_ONLY.items())):
        raise ValueError("capacity v2 failure identity differs")
    for budget in (8192, 16384):
        directory = folder / f"budget-{budget:05d}"
        done = read(directory / "DONE.json")
        if (done.get("status") != "complete" or done.get("budget") != budget
                or done.get("result_sha256") != sha(directory / "RESULT.json")
                or done.get("reservation_sha256") != sha(directory / "RESERVED.json")
                or failed["completed_budget_done_sha256"][str(budget)] != sha(directory / "DONE.json")):
            raise ValueError("capacity v2 completed budget linkage differs")
    times = [qualified_proof["finished"], reserved["started"], failed["finished"]]
    if any(not capacity._finite_number(value) for value in times) or times != sorted(times):
        raise ValueError("capacity failure chronology differs")
    return {"failed_path": str(path.resolve()), "failed_sha256": sha(path), "artifact_sha256": contract["artifact_sha256"],
        "finished": failed["finished"], "completed_budgets": [8192, 16384], "failed_budget": 32768,
        "unattempted_budgets": [49152, 65536], "accepted_as_capacity_success": False}


def diagnostic_leaf(value: dict[str, Any], kind: str, shape: list[int], dtype: str) -> None:
    tolerance = attention_diagnostic.POLICY["tolerances"][kind]
    if (value.get("shape") != shape or value.get("dtype") != dtype or value.get("tolerance") != tolerance
            or value.get("finite") is not True or value.get("passed") is not True
            or value.get("elementwise_passed") is not True or value.get("relative_l2_passed") is not True
            or type(value.get("mismatched_elements")) is not int or value["mismatched_elements"] != 0
            or any(not capacity._finite_number(value.get(key)) or value[key] < 0 for key in
                   ("error_l2_norm", "reference_l2_norm", "relative_l2_error", "max_abs_error"))
            or value["relative_l2_error"] > tolerance["relative_l2"]
            or not math.isclose(value["relative_l2_error"], value["error_l2_norm"] / max(value["reference_l2_norm"], 1e-30), rel_tol=1e-12, abs_tol=1e-15)
            or type(value.get("exact_equal")) is not bool
            or (value["exact_equal"] and (value["error_l2_norm"] != 0 or value["max_abs_error"] != 0))):
        raise ValueError("attention diagnostic raw comparison failed")


def load_attention_diagnostic(path: Path, policy: dict[str, Any]) -> dict[str, Any]:
    contract, folder = policy["attention_diagnostic"], path.parent
    if not capacity._sha256_value(contract.get("done_sha256")):
        raise ValueError("attention diagnostic DONE pin is unresolved")
    if path.name != "DONE.json" or any((folder / name).exists() for name in ("FAILED.json", "PARTIAL.json")):
        raise ValueError("attention diagnostic is not cleanly complete")
    verify_artifacts(folder, contract["artifact_sha256"])
    done, result, reserved = (read(folder / name) for name in ("DONE.json", "RESULT.json", "RESERVED.json"))
    if (sha(path) != contract["done_sha256"] or done["status"] != "diagnostic_complete"
            or result["status"] != "comparisons_passed" or reserved["status"] != "reserved"
            or done["result_sha256"] != sha(folder / "RESULT.json")
            or done["reservation_sha256"] != sha(folder / "RESERVED.json")
            or result["reservation_sha256"] != done["reservation_sha256"]
            or reserved["machine_sha256"] != original.MACHINE_SHA256
            or result["policy"] != attention_diagnostic.POLICY or reserved["policy"] != result["policy"]
            or done["policy_sha256"] != hash_json(attention_diagnostic.POLICY)):
        raise ValueError("attention diagnostic terminal/policy binding differs")
    for value in (done, result, reserved):
        if (value["schema_version"] != attention_diagnostic.SCHEMA
                or any(value.get(key) is not flag for key, flag in attention_diagnostic.FLAGS.items())):
            raise ValueError("attention diagnostic scope changed")
    if any(result.get(key) != value for key, value in reserved.items() if key != "status"):
        raise ValueError("attention diagnostic changed its reservation")
    actual_sources = attention_diagnostic.source_index()
    if capacity._source_digests(reserved["sources"]["campaign"]) != capacity._source_digests(actual_sources["campaign"]):
        raise ValueError("attention diagnostic campaign dependency differs")
    if ({key: value["sha256"] for key, value in reserved["sources"]["installed_packages"].items()}
            != {key: value["sha256"] for key, value in actual_sources["installed_packages"].items()}):
        raise ValueError("attention diagnostic installed kernel/checkpoint bytes differ")
    records = result["records"]
    if (len(records) != 8 or done.get("comparisons_passed") is not True or result.get("comparisons_passed") is not True
            or done["reports_sha256"] != result["reports_sha256"]):
        raise ValueError("attention diagnostic matrix incomplete")
    for index, (record, config) in enumerate(zip(records, attention_diagnostic.configurations(), strict=True)):
        name = f"configuration-{index:02d}.json"
        if (read(folder / "reports" / name) != {"schema_version": attention_diagnostic.SCHEMA, **record}
                or sha(folder / "reports" / name) != done["reports_sha256"][name]
                or hash_json(record["config"]) != hash_json(config) or record.get("comparisons_passed") is not True):
            raise ValueError("attention diagnostic report product differs")
        tokens, dtype = config["prefix_tokens"] + 32, f"torch.{'float32' if config['precision'] == 'fp32' else 'bfloat16'}"
        diagnostic_leaf(record["comparisons"]["output"], "output", [1, 32, 64, 128], dtype)
        for key in ("query", "key", "value"):
            value = record["comparisons"]["gradients"][key]
            if key == "query" and not config["query_requires_grad"]:
                if value != {"absent_in_both": True, "passed": True}:
                    raise ValueError("attention diagnostic absent query gradient differs")
            else:
                diagnostic_leaf(value, "gradient", [1, 64, 32, 128] if key == "query" else [1, 8, tokens, 128], dtype)
        for variant, invocations in (("original", 1), ("checkpointed", 2)):
            value = record[variant]
            if (value["attention_invocations"] != invocations or value["cache_updates"] != 2
                    or value["cache_tokens_before_and_after"] != tokens
                    or value["cache_geometry_storage_versions_unchanged"] is not True
                    or value["mask_shape"] != [1, 1, 32, tokens]
                    or value["compact_kv_shape"] != [1, 8, tokens, 128]
                    or value["query_gradient_present"] is not config["query_requires_grad"]
                    or value["input_sha256"] != record["original"]["input_sha256"]):
                raise ValueError("attention diagnostic cache or recomputation proof differs")
    return {"done_path": str(path.resolve()), "done_sha256": sha(path), "artifact_sha256": contract["artifact_sha256"],
        "sources": reserved["sources"], "finished": done["finished"], "configurations": 8,
        "diagnostic_only": True, "not_mapper_or_capacity_qualification": True}


def load_admission_evidence(legacy_failed: Path, prior_failed: Path, qualified_v2_done: Path,
                            capacity_failed: Path, attention_done: Path, policy: dict[str, Any]) -> dict[str, Any]:
    old = qualified.load_legacy_failure(legacy_failed, policy)
    prior = qualified.load_prior_canonical_failure(prior_failed, policy, old)
    previous = load_qualified_v2(qualified_v2_done, policy, old, prior)
    return {"legacy_failure": old, "prior_canonical_failure": prior, "qualified_v2": previous,
        "capacity_v2_failure": load_capacity_failure(capacity_failed, policy, previous),
        "attention_diagnostic": load_attention_diagnostic(attention_done, policy)}


@contextmanager
def target_attention(target: Any, implementation: str) -> Iterator[None]:
    """Change only this tiny target's configs; never patch a dependency/global kernel."""
    configs = {id(module.config): module.config for module in target.modules() if hasattr(module, "config")}
    if not configs or any(config._attn_implementation != "sdpa" for config in configs.values()):
        raise ValueError("fresh target must start on standard SDPA")
    if implementation not in ("sdpa", attention.ATTENTION_ALIAS):
        raise ValueError("unrecognized target attention implementation")
    if implementation == attention.ATTENTION_ALIAS:
        registration = attention.attention_recompute_registration()
        if registration["registered"] is not True or registration["mask_is_sdpa_mask"] is not True:
            raise ValueError("attention alias or exact SDPA mask is unregistered")
    try:
        for config in configs.values():
            config._attn_implementation = implementation
        yield
    finally:
        for config in configs.values():
            config._attn_implementation = "sdpa"


@contextmanager
def observe_cache_updates(target: Any, traces: list[dict[str, Any]]) -> Iterator[None]:
    """Keep metadata only; the instance wrapper never retains the cache or tensors."""
    def before(_module: Any, _args: Any, kwargs: dict[str, Any]) -> None:
        cache = kwargs["past_key_values"]
        prefix = [int(cache.get_seq_length(layer)) for layer in range(2)]
        suffix = int(kwargs["input_ids"].shape[1])
        if prefix[0] != prefix[1] or kwargs.get("use_cache") is not False:
            raise ValueError("qualification cache prefix/use_cache differs")
        record: dict[str, Any] = {"question": len(traces), "prefix_tokens": prefix[0], "suffix_tokens": suffix,
            "mask_tokens": int(kwargs["attention_mask"].shape[-1]), "updates": []}
        traces.append(record)
        update = cache.update.__func__
        def observed(self: Any, key: Any, value: Any, layer: int, *args: Any, **kw: Any) -> Any:
            length_before = int(self.get_seq_length(layer))
            result = update(self, key, value, layer, *args, **kw)
            record["updates"].append({"layer": layer, "before": length_before,
                "added": int(key.shape[-2]), "after": int(self.get_seq_length(layer))})
            return result
        cache.update = MethodType(observed, cache)
    handle = target.register_forward_pre_hook(before, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


def validate_cache_traces(traces: Any, prefixes: list[int]) -> None:
    expected = []
    for index in range(32):
        prefix = prefixes[index // 8]
        expected.append({"question": index, "prefix_tokens": prefix, "suffix_tokens": 3, "mask_tokens": prefix + 3,
            "updates": [{"layer": layer, "before": prefix, "added": 3, "after": prefix + 3} for layer in range(2)]})
    if hash_json(traces) != hash_json(expected):
        raise ValueError("mutable cache was replayed, length changed or question coverage differs")


def validate_attention_execution(value: dict[str, Any], prefixes: list[int]) -> None:
    registration = value["registration"]
    if (any(registration.get(key) != expected for key, expected in attention.attention_recompute_policy().items())
            or registration.get("attention_callable") != attention.sdpa_recompute_kv_forward.__qualname__
            or registration.get("registered") is not True or registration.get("mask_is_sdpa_mask") is not True
            or registration.get("alias") != attention.ATTENTION_ALIAS
            or registration.get("checkpoint_use_reentrant") is not False
            or registration.get("checkpoint_boundary") != "attention-interface-after-cache-update"
            or registration.get("module_source_sha256") != sha(Path(attention.__file__))
            or value.get("source_attention_implementation") != "sdpa"
            or value.get("reference_attention_implementation") != "sdpa"
            or value.get("streamed_attention_implementation") != attention.ATTENTION_ALIAS):
        raise ValueError("attention alias, exact mask or reference implementation differs")
    zero = {key: 0 for key in attention.attention_recompute_counters()}
    capture = {**zero, "wrapper_calls": 8, "delegated_calls": 8}
    streamed = {**zero, "wrapper_calls": 64, "masked_calls": 64, "checkpointed_calls": 64,
                "kernel_forward_calls": 64, "kernel_recompute_calls": 64}
    for key, expected in (("capture_counters", capture), ("fresh_full_reference_counters", zero),
                          ("fresh_full_control_counters", zero), ("streamed_counters", streamed)):
        if hash_json(value.get(key)) != hash_json(expected):
            raise ValueError("no-grad delegation or real attention backward recomputation differs")
    if set(value["cache_traces"]) != {"fresh_full_reference", "fresh_full_control", "streamed"}:
        raise ValueError("cache traces lack a required variant")
    for traces in value["cache_traces"].values():
        validate_cache_traces(traces, prefixes)


def update_variant(mapper: Any, target: Any, captures: Any, groups: Any, *, streamed: bool, chunk_tokens: int) -> dict[str, Any]:
    initial = {name: value.detach().cpu().clone() for name, value in mapper.state_dict().items()}
    optimizer = original.RecordingAdamW([mapper.down, mapper.up], **original.OPTIMIZER)
    traces: list[dict[str, Any]] = []
    attention.reset_attention_recompute_counters()
    if streamed:
        with target_attention(target, attention.ATTENTION_ALIAS), observe_cache_updates(target, traces):
            result = runtime.streamed_four_context_update(mapper, target, captures, groups, optimizer,
                token_chunk_size=chunk_tokens, mse_weight=0.05, margin_weight=0.1, margin=1.0,
                gradient_clip=1.0, use_checkpoint=True)
        if (result.contexts, result.questions, result.supervised_tokens) != (4, 32, 64):
            raise ValueError("streamed objective product differs")
        metrics = {key: value for key, value in asdict(result).items() if key in legacy.EXPECTED_OBJECTIVE_METRICS}
    else:
        with target_attention(target, "sdpa"), observe_cache_updates(target, traces):
            metrics = reference_update(mapper, target, captures, groups, optimizer)
    if any(not math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("canonical variant metrics are nonfinite")
    frozen_before = {name: original.tensor_hash(value) for name, value in initial.items() if name not in {"down", "up"}}
    frozen_after = {name: original.tensor_hash(value) for name, value in mapper.state_dict().items() if name not in {"down", "up"}}
    if frozen_before != frozen_after or any(parameter.grad is not None for parameter in mapper.parameters() if not parameter.requires_grad):
        raise AssertionError("frozen canonical mapper state changed")
    validate_cache_traces(traces, [capture["source"].shape[1] for capture in captures])
    return {"attention_counters": attention.attention_recompute_counters(), "cache_traces": traces, "metrics": metrics, "gradients": dict(zip(("down", "up"), optimizer.recorded_gradients, strict=True)),
            "deltas": {name: getattr(mapper, name).detach().cpu() - initial[name] for name in ("down", "up")},
            "frozen_mapper_state_sha256_before": hash_json(frozen_before),
            "frozen_mapper_state_sha256_after": hash_json(frozen_after), "frozen_mapper_state_unchanged": True,
            "initial_sha256": hash_json({name: original.tensor_hash(value) for name, value in initial.items()})}

@torch.no_grad()
def compare_cache_paths(mapper: Any, target: Any, captures: Any, chunk_tokens: int) -> tuple[list[dict[str, Any]], Any]:
    reports = []
    dtype_evidence = None
    for context, capture in enumerate(captures):
        prediction = reference_prediction(mapper, capture["source"])
        reference = original.cache_module.build_cache_from_content(prediction, target, batch_size=1)
        actual = runtime.build_mapped_cache_chunked(mapper, capture["source"], target,
                                                   token_chunk_size=chunk_tokens, use_checkpoint=True)
        reference_layers, actual_layers = list(original.mapper_module.pairs(reference)), list(original.mapper_module.pairs(actual))
        if len(reference_layers) != 2 or len(actual_layers) != 2:
            raise ValueError("canonical cache probe layer coverage differs")
        layers = {}
        for layer, (left, right) in enumerate(zip(actual_layers, reference_layers, strict=True)):
            layers[str(layer)] = {}
            for kind, value, expected in zip(("key", "value"), left, right, strict=True):
                comparison = diagnostic.comparison(value, expected, "cache")
                comparison["exact_equal"] = torch.equal(value, expected)
                comparison["dtype"] = str(value.dtype)
                comparison["device"] = str(value.device)
                if value.dtype != expected.dtype or value.device != expected.device:
                    raise ValueError("canonical cache dtype/placement differs")
                layers[str(layer)][kind] = comparison
        reports.append({"context": context, "layers": layers})
        if context == 0:
            dtype_evidence = {"layers": len(actual_layers), "key_dtypes": sorted({str(key.dtype) for key, _ in actual_layers}),
                "value_dtypes": sorted({str(value.dtype) for _, value in actual_layers}),
                "key_devices": sorted({str(key.device) for key, _ in actual_layers}),
                "value_devices": sorted({str(value.device) for _, value in actual_layers}),
                "uses_actual_canonical_cache_builder": True, "use_checkpoint": True}
        del prediction, reference, actual, reference_layers, actual_layers
    return reports, dtype_evidence

@torch.no_grad()
def compare_captures(source: Any, target: Any) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, Any]]]:
    """Exercise v3 no-grad capture against native unrotation and independent dense alignment."""
    captures, reports = [], []
    for context, tokens in enumerate(original.CONTEXT_TOKENS):
        size = 3 * tokens
        source_offsets = [(index, min(index + 2, size)) for index in range(0, size, 2)]
        target_offsets = [(index, index + 3) for index in range(0, size, 3)]
        plan = original.alignment_module.token_overlap_plan(source_offsets, target_offsets, text_length=size)
        source_ids = torch.tensor([[3 + (index * 7 + context * 11) % 250 for index in range(len(source_offsets))]],
                                 device=original.cache_module._model_input_device(source))
        target_ids = torch.tensor([[3 + (index * 9 + context * 13) % 250 for index in range(tokens)]],
                                 device=original.cache_module._model_input_device(target))
        source_output = source(input_ids=source_ids, use_cache=True, logits_to_keep=1)
        native_source = original.cache_module._capture_content_to_device(source_output.past_key_values, source, source_ids.device)
        reference_source = torch.matmul(plan.to_dense().to(native_source.device), native_source).cpu().bfloat16()
        del source_output, native_source
        target_output = target(input_ids=target_ids, use_cache=True, logits_to_keep=1)
        reference_target = original.cache_module._capture_content_to_device(target_output.past_key_values, target, torch.device("cpu")).bfloat16()
        del target_output
        with original.forbid_dense_alignment(), target_attention(target, attention.ATTENTION_ALIAS):
            capture = runtime.capture_training_pair_cpu(source, target, source_ids, target_ids, plan,
                                                        token_chunk_size=original.CHUNK_TOKENS)
        if any(value.device.type != "cpu" or value.dtype != torch.bfloat16 or value.requires_grad for value in capture.values()):
            raise ValueError("v3 capture dtype/device/detachment differs")
        reports.append({"context": context, "source_tokens": len(source_offsets), "target_tokens": tokens,
            "sparse_edges": plan.weight.numel(), "source": original.compare(capture["source"], reference_source, "capture"),
            "target": original.compare(capture["target"], reference_target, "capture"),
            "capture_sha256": {key: original.tensor_hash(value) for key, value in capture.items()},
            "source_sparse_no_dense_verified": True, "actual_v3_capture_exercised": True})
        captures.append(capture)
    return captures, reports

def evaluate_configuration(config: dict[str, Any], policy: dict[str, Any], *, fp32: bool) -> dict[str, Any]:
    seed, prefixes, chunk = config["seed"], config["prefix_tokens"], config["chunk_tokens"]
    with legacy.configured_original(seed, prefixes, chunk):
        registration = attention.register_attention_recompute()
        source, target = legacy.fresh_models(seed, fp32=fp32)
        if source.config._attn_implementation != "sdpa" or target.config._attn_implementation != "sdpa":
            raise ValueError("reference/source must use standard SDPA")
        before = legacy.frozen_hashes(source, target)
        placement = original.placement(target, require_cuda=True)
        attention.reset_attention_recompute_counters()
        captures, capture_checks = compare_captures(source, target)
        capture_counters = attention.attention_recompute_counters()
        if not legacy.capture_checks_pass(capture_checks):
            raise AssertionError("canonical capture checks failed")
        groups = original.question_groups()
        full_a, full_b, streamed = (original.fresh_mapper(torch.device("cuda:0")) for _ in range(3))
        if len({original.state_hash(mapper) for mapper in (full_a, full_b, streamed)}) != 1:
            raise AssertionError("canonical initial mapper states differ")
        cache_checks, cache_dtype = compare_cache_paths(full_a, target, captures, chunk)
        reference = update_variant(full_a, target, captures, groups, streamed=False, chunk_tokens=chunk)
        control = update_variant(full_b, target, captures, groups, streamed=False, chunk_tokens=chunk)
        actual = update_variant(streamed, target, captures, groups, streamed=True, chunk_tokens=chunk)
        control_comparison = diagnostic.compare_variants(control, reference)
        execution_comparison = diagnostic.compare_variants(actual, reference)
        after = legacy.frozen_hashes(source, target)
        if before != after or any(parameter.grad is not None for model in (source, target) for parameter in model.parameters()):
            raise AssertionError("frozen canonical source/target changed")
        if original.placement(target, require_cuda=True) != placement:
            raise AssertionError("canonical receiver placement changed")
        attention_execution = {"registration": registration, "capture_counters": capture_counters,
            "source_attention_implementation": source.config._attn_implementation,
            "reference_attention_implementation": "sdpa", "streamed_attention_implementation": attention.ATTENTION_ALIAS,
            "cache_traces": {name: value["cache_traces"] for name, value in
                (("fresh_full_reference", reference), ("fresh_full_control", control), ("streamed", actual))},
            **{name + "_counters": value["attention_counters"] for name, value in
                (("fresh_full_reference", reference), ("fresh_full_control", control), ("streamed", actual))}}
        validate_attention_execution(attention_execution, prefixes)
        return {"attention_execution": attention_execution, "config": config, "precision": "fp32" if fp32 else "bf16", "canonical_block_tokens": BLOCK_TOKENS,
            "contexts": 4, "questions": 32, "supervised_tokens": 64,
            "capture_checks": capture_checks, "capture_checks_passed": True,
            "cache_checks": cache_checks, "cache_checks_passed": cache_checks_pass(cache_checks),
            "cache_exact_equal": all(value["exact_equal"] for report in cache_checks for layer in report["layers"].values() for value in layer.values()),
            "dtype_evidence": {"frozen_source": legacy.state_dtype_summary(source), "frozen_receiver": legacy.state_dtype_summary(target),
                "mapper": legacy.state_dtype_summary(streamed), "capture": {"source_dtypes": ["torch.bfloat16"],
                "target_dtypes": ["torch.bfloat16"], "devices": ["cpu"]}, "cache_probe": cache_dtype, "not_end_to_end_fp32": True},
            "fresh_full_control": control_comparison, "streamed_vs_fresh_full": execution_comparison,
            "fresh_full_control_original_strict_passed": legacy.strict_original_pass(control_comparison),
            "streamed_vs_fresh_full_global_norm_passed": legacy.global_norm_pass(execution_comparison, policy),
            "streamed_vs_fresh_full_original_strict_passed": legacy.strict_original_pass(execution_comparison),
            "fresh_full_control_elementwise_failures": legacy.elementwise_failures(control_comparison),
            "streamed_vs_fresh_full_elementwise_failures": legacy.elementwise_failures(execution_comparison),
            "frozen_models_sha256_before": before, "frozen_models_sha256_after": after,
            "frozen_model_gradients_absent": True, "frozen_mapper_state_unchanged": True,
            "frozen_mapper_state_sha256": {name: {"before": value["frozen_mapper_state_sha256_before"],
                "after": value["frozen_mapper_state_sha256_after"]}
                for name, value in (("fresh_full_reference", reference), ("fresh_full_control", control), ("streamed", actual))},
            "receiver_modules": placement}

def evaluate_matrix(policy: dict[str, Any], emit: Callable[[str, dict[str, Any]], None], progress: dict[str, Any]) -> dict[str, Any]:
    records = []
    for index, config in enumerate(legacy.matrix(policy)):
        progress.update(stage="configuration", current_configuration=index, current_config=config)
        fp32 = evaluate_configuration(config, policy, fp32=True)
        bf16 = evaluate_configuration(config, policy, fp32=False)
        record = {"config": config, "fp32": fp32, "bf16": bf16,
            "gpu_fp32_mathematical_parity_passed": fp32["fresh_full_control_original_strict_passed"] and fp32["streamed_vs_fresh_full_original_strict_passed"],
            "bf16_fresh_full_control_passed": bf16["fresh_full_control_original_strict_passed"],
            "bf16_numerical_qualification_passed": bf16["streamed_vs_fresh_full_global_norm_passed"],
            "strict_capture_cache_checks_passed": all(value["capture_checks_passed"] and value["cache_checks_passed"] for value in (fp32, bf16))}
        record["passed"] = all(record[key] is True for key in ("gpu_fp32_mathematical_parity_passed", "bf16_fresh_full_control_passed",
            "bf16_numerical_qualification_passed", "strict_capture_cache_checks_passed"))
        records.append(record)
        emit(f"configuration-{index:02d}", record)
        progress["completed_configurations"] = [{"config": value["config"], "passed": value["passed"]} for value in records]
        gc.collect()
        torch.cuda.empty_cache()
    return {"records": records, "all_predeclared_configurations_passed": all(record["passed"] for record in records)}

def validate_precision_record(record: dict[str, Any], config: dict[str, Any], precision: str) -> None:
    """Recount the existing raw tolerances plus the actual v3 execution proof."""
    if any(value.get("actual_v3_capture_exercised") is not True for value in record.get("capture_checks", [])):
        raise ValueError("qualification did not exercise actual v3 capture")
    # The pinned v2 checker validates identical geometry/arithmetic; its version
    # marker is projected only in memory, never written into a v3 record.
    projected = {**record, "capture_checks": [
        {**value, "actual_v2_capture_exercised": True} for value in record["capture_checks"]]}
    capacity._canonical_precision(projected, config, precision)
    validate_attention_execution(record["attention_execution"], config["prefix_tokens"])


def validate_matrix_records(records: Any, policy: dict[str, Any]) -> None:
    if not isinstance(records, list) or len(records) != 12:
        raise ValueError("qualification requires all twelve configurations")
    for record, config in zip(records, legacy.matrix(policy), strict=True):
        if hash_json(record.get("config")) != hash_json(config):
            raise ValueError("qualification configuration product/order differs")
        for precision in ("fp32", "bf16"):
            validate_precision_record(record[precision], config, precision)
        if any(record.get(key) is not True for key in (
                "gpu_fp32_mathematical_parity_passed", "bf16_fresh_full_control_passed",
                "bf16_numerical_qualification_passed", "strict_capture_cache_checks_passed", "passed")):
            raise ValueError("qualification contains a failed predeclared configuration")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-failed", type=Path, required=True)
    parser.add_argument("--prior-canonical-failed", type=Path, required=True)
    parser.add_argument("--qualified-v2-done", type=Path, required=True)
    parser.add_argument("--capacity-v2-failed", type=Path, required=True)
    parser.add_argument("--attention-diagnostic-done", type=Path, required=True)
    args = parser.parse_args()
    policy = load_policy()
    sources = source_index(policy)
    if torch.cuda.is_initialized() or sha(Path("/etc/machine-id")) != original.MACHINE_SHA256:
        raise ValueError("attention qualification requires original A100 host before CUDA")
    if any(not Path(value["path"]).is_relative_to(original.ROOT) for value in sources.values()):
        raise ValueError("qualification sources must originate in campaign root")
    leases = original.verify_leases(os.environ)
    output = original.validate_output(args.output)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0,1,2,3,4,5,6,7"):
        raise ValueError("physical CUDA numbering must remain 0..7")
    versions = training.verify_runtime_versions()
    numerical = training.configure_numerical_policy()
    def evidence() -> dict[str, Any]:
        return load_admission_evidence(args.legacy_failed, args.prior_canonical_failed, args.qualified_v2_done,
            args.capacity_v2_failed, args.attention_diagnostic_done, policy)
    admission = evidence()
    output.mkdir()
    reservation = {"schema_version": SCHEMA, "status": "reserved", "started": time.time(),
        "machine_sha256": original.MACHINE_SHA256, "policy": policy, "policy_sha256": POLICY_SHA256,
        **admission, "source_sha256": sources, "leases": leases, "runtime": versions,
        "numerical_policy": numerical, "reference_source_sha256": sha(Path(qualified.__file__)),
        "runner_source_sha256": sha(Path(__file__)), **FLAGS}
    original.write_new(output / "RESERVED.json", reservation)
    reports = output / "reports"
    reports.mkdir()
    progress: dict[str, Any] = {"stage": "device_admission", "completed_configurations": []}
    try:
        if any(value["finished"] > reservation["started"] for value in admission.values()):
            raise ValueError("qualification predates prerequisite evidence")
        if torch.cuda.device_count() != 8 or any("A100" not in torch.cuda.get_device_name(index) for index in range(8)):
            raise ValueError("eight admitted A100 devices required")
        def emit(name: str, report: dict[str, Any]) -> None:
            original.write_new(reports / f"{name}.json", {"schema_version": SCHEMA, "report": report, **FLAGS})
        outcome = evaluate_matrix(policy, emit, progress)
        if not outcome["all_predeclared_configurations_passed"]:
            raise AssertionError("one or more predeclared attention qualification configurations failed")
        validate_matrix_records(outcome["records"], policy)
        if source_index(policy) != sources or original.verify_leases(os.environ) != leases or evidence() != admission:
            raise AssertionError("qualification source, lease or historical evidence changed")
        report_hashes = {f"configuration-{index:02d}.json": sha(reports / f"configuration-{index:02d}.json") for index in range(12)}
        result = {**reservation, "status": STATUS, "finished": time.time(), "matrix": outcome,
            "reports_sha256": report_hashes, "reservation_sha256": sha(output / "RESERVED.json")}
        original.write_new(output / "RESULT.json", result)
        original.write_new(output / "DONE.json", {"schema_version": SCHEMA, "status": STATUS,
            "all_predeclared_configurations_passed": True, "result_sha256": sha(output / "RESULT.json"),
            "reservation_sha256": sha(output / "RESERVED.json"), "reports_sha256": report_hashes,
            "policy_sha256": POLICY_SHA256, "source_sha256": sources, "finished": time.time(), **FLAGS})
    except BaseException as exc:
        original.write_new(output / "PARTIAL.json", {"schema_version": SCHEMA, "status": "partial", "progress": progress,
            "policy_sha256": POLICY_SHA256, **admission, **FLAGS})
        original.write_new(output / "FAILED.json", {"schema_version": SCHEMA, "status": "failed", "finished": time.time(),
            "error_type": type(exc).__name__, "error_sha256": hashlib.sha256(str(exc).encode()).hexdigest(),
            "partial_sha256": sha(output / "PARTIAL.json"), "reservation_sha256": sha(output / "RESERVED.json"), **FLAGS})
        raise


if __name__ == "__main__":
    main()
