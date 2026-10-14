#!/usr/bin/env python3
"""Public tiny-model qualification of detached-cache, chunked mapper VJPs.

Frozen standard-SDPA full-graph reference, unchanged objective/tolerances, all
12 historical configurations plus four prospectively fixed canonical boundaries.
This is a numerical gate only; neither capacity nor training quality is claimed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import math
import os
from pathlib import Path
import time
from typing import Any, Callable

import torch
import canonical_qualification_runner_v3 as qualified
import long_context_runtime_v7 as runtime
import run_public_capacity_v7 as capacity

legacy, original, diagnostic, training = qualified.legacy, qualified.original, qualified.diagnostic, qualified.training
attention = qualified.attention
sha, hash_json, read = qualified.sha, qualified.hash_json, qualified.read
reference_update = qualified.reference_update
compare_captures, compare_cache_paths = qualified.compare_captures, qualified.compare_cache_paths
cache_checks_pass = qualified.cache_checks_pass
validate_cache_traces, validate_attention_execution = qualified.validate_cache_traces, qualified.validate_attention_execution
target_attention, observe_cache_updates = qualified.target_attention, qualified.observe_cache_updates
HERE = Path(__file__).resolve().parent
SCHEMA = "long-context-vjp-qualification/v1"
STATUS = "qualified_detached_cache_vjp_one_step_numerically"
BLOCK_TOKENS = 1024
QUALIFIED_DONE_SHA256 = "d13f7b00a96dd3f2c1e31e58541c45a8d98b47886d6a58e4e711d62ffeced644"
FAILED_SHA256 = "55e7e96e1bd878aec192039f9581dd7805b4f240e00b897b791eb4531e63d298"
FLAGS = {"random_tiny_models_only": True, "parent_checkpoint_loaded": False,
         "experiment_split_read": False, "public_model_capacity_claimed": False,
         "training_admissible": False, "reference_uses_standard_sdpa": True,
         "all_original_attempts_preserved": True, "no_model_offload": True}


def configurations() -> list[dict[str, Any]]:
    return [*legacy.matrix(qualified.load_policy()), *[
        {"seed": 2026101004, "prefix_tokens": [n, n+2, n-1, n+1], "chunk_tokens": 1024}
        for n in (1023, 1024, 1025, 2053)]]


def load_policy() -> dict[str, Any]:
    return {**qualified.load_policy(), "vjp_qualification": {
        "schema": SCHEMA, "matrix": configurations(), "configurations": 16,
        "precisions": ["fp32", "bf16"], "reference": "unchanged independent full standard-SDPA graph",
        "method": runtime.vjp_policy(), "tolerances_unchanged": True,
        "quality_outcomes_seen": False, "all_failed_outcomes_retained": True,
        "capacity_required_separately": True}}


def source_index() -> dict[str, dict[str, str]]:
    sources = capacity.source_index()
    for module in (runtime, qualified):
        filename = module.__file__
        if not isinstance(filename, str):
            raise ValueError("VJP dependency lacks a concrete source origin")
        path = Path(filename).resolve()
        if path.parent != HERE or path.is_symlink():
            raise ValueError("VJP dependency imported outside source bundle")
        sources[path.name] = {"path": str(path), "sha256": sha(path)}
    path = Path(__file__).resolve()
    sources[path.name] = {"path": str(path), "sha256": sha(path)}
    if (runtime.capture_training_pair_cpu is not capacity.implementation.capture_training_pair_cpu
            or runtime.build_mapped_cache_chunked is not capacity.implementation.build_mapped_cache_chunked):
        raise ValueError("VJP repair changed inference/cache/capture operations")
    return dict(sorted(sources.items()))


def validate_vjp_counters(value: dict[str, Any], prefixes: list[int], layers: int = 2) -> None:
    expected = {
        "receiver_backward_calls": 32, "receiver_leaf_groups": 32*layers,
        "receiver_leaf_tensors": 64*layers, "cotangent_tensors_cpu": 64*layers,
        "mapper_replay_chunks": 8*layers*sum(math.ceil(n/1024) for n in prefixes),
        "mapper_vjp_calls": 8*layers*sum(math.ceil(n/1024) for n in prefixes),
        "live_mapper_chunks": 0, "max_live_mapper_chunks": 1,
    }
    if value != expected or any(type(v) is not int for v in value.values()):
        raise ValueError("VJP execution did not visit every leaf and one bounded replay chunk")


def memory() -> dict[str, dict[str, int]]:
    return {str(i): {"allocated_bytes": torch.cuda.max_memory_allocated(i),
                     "reserved_bytes": torch.cuda.max_memory_reserved(i)} for i in range(8)}


def update_variant(mapper: Any, target: Any, captures: Any, groups: Any, *, streamed: bool, chunk_tokens: int) -> dict[str, Any]:
    initial = {name: value.detach().cpu().clone() for name, value in mapper.state_dict().items()}
    optimizer = original.RecordingAdamW([mapper.down, mapper.up], **original.OPTIMIZER)
    traces: list[dict[str, Any]] = []
    attention.reset_attention_recompute_counters()
    runtime.reset_vjp_counters()
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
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
    vjp = runtime.vjp_counters()
    if streamed:
        validate_vjp_counters(vjp, [capture["source"].shape[1] for capture in captures])
    elif any(vjp.values()):
        raise ValueError("independent reference called VJP helper")
    return {"vjp_execution": vjp, "cuda_peak_memory": memory(), "attention_counters": attention.attention_recompute_counters(), "cache_traces": traces, "metrics": metrics, "gradients": dict(zip(("down", "up"), optimizer.recorded_gradients, strict=True)),
            "deltas": {name: getattr(mapper, name).detach().cpu() - initial[name] for name in ("down", "up")},
            "frozen_mapper_state_sha256_before": hash_json(frozen_before),
            "frozen_mapper_state_sha256_after": hash_json(frozen_after), "frozen_mapper_state_unchanged": True,
            "initial_sha256": hash_json({name: original.tensor_hash(value) for name, value in initial.items()})}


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
        return {"vjp_execution": actual["vjp_execution"],
            "cuda_peak_memory": {"reference": reference["cuda_peak_memory"], "control": control["cuda_peak_memory"], "vjp": actual["cuda_peak_memory"]},
            "attention_execution": attention_execution, "config": config, "precision": "fp32" if fp32 else "bf16", "canonical_block_tokens": BLOCK_TOKENS,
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
    for index, config in enumerate(configurations()):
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


def validate_matrix_records(records: Any, policy: dict[str, Any]) -> None:
    if not isinstance(records, list) or len(records) != len(configurations()):
        raise ValueError("VJP qualification requires all sixteen configurations")
    for record, config in zip(records, configurations(), strict=True):
        if hash_json(record.get("config")) != hash_json(config):
            raise ValueError("VJP configuration product/order differs")
        for precision in ("fp32", "bf16"):
            qualified.validate_precision_record(record[precision], config, precision)
            validate_vjp_counters(record[precision]["vjp_execution"], config["prefix_tokens"])
        if any(record.get(key) is not True for key in (
            "gpu_fp32_mathematical_parity_passed", "bf16_fresh_full_control_passed",
            "bf16_numerical_qualification_passed", "strict_capture_cache_checks_passed", "passed")):
            raise ValueError("VJP qualification contains a failed fixed configuration")


def admission(qualified_done: Path, failed: Path) -> dict[str, Any]:
    proof = capacity.predecessor.verify_canonical_qualification(
        qualified_done, QUALIFIED_DONE_SHA256, capacity.predecessor.source_index())
    if (sha(failed) != FAILED_SHA256 or failed.name != "FAILED.json"
            or (failed.parent/"DONE.json").exists()):
        raise ValueError("preserved capacity-v7 failure differs")
    value = read(failed)
    if (value.get("out_of_memory") is not True or value.get("training_admissible") is not False
            or value.get("phase") != {"budget":49152,"context":0,"stage":"four_context_backward","update":2}
            or value.get("reservation_sha256") != sha(failed.parent/"RESERVED.json")):
        raise ValueError("capacity-v7 failure identity differs")
    return {"canonical_qualification": proof, "capacity_v7_failed_sha256": sha(failed),
            "capacity_v7_finished":value["finished"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--canonical-qualified-done", type=Path, required=True)
    parser.add_argument("--capacity-v7-failed", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.is_initialized() or sha(Path("/etc/machine-id")) != original.MACHINE_SHA256:
        raise ValueError("VJP qualification requires original A100 host before CUDA")
    policy, sources = load_policy(), source_index()
    if any(not Path(v["path"]).is_relative_to(original.ROOT) for v in sources.values()):
        raise ValueError("qualification sources must originate in campaign root")
    leases = original.verify_leases(os.environ)
    versions = training.verify_runtime_versions()
    numerical = training.configure_numerical_policy()
    execution_policy = capacity.verify_execution_policy()
    proof = admission(args.canonical_qualified_done, args.capacity_v7_failed)
    output = original.validate_output(args.output)
    output.mkdir()
    reserved = {"schema_version":SCHEMA,"status":"reserved","started":time.time(),
        "machine_sha256":original.MACHINE_SHA256,"policy":policy,"policy_sha256":hash_json(policy),
        "source_sha256":sources,"leases":leases,"runtime":versions,"numerical_policy":numerical,
        "execution_policy":execution_policy,"admission":proof,**FLAGS}
    original.write_new(output/"RESERVED.json",reserved)
    (output/"reports").mkdir()
    progress: dict[str,Any] = {"stage":"device_admission","completed_configurations":[]}
    try:
        if (torch.cuda.device_count()!=8 or any("A100" not in torch.cuda.get_device_name(i) for i in range(8))
                or os.environ.get("CUDA_VISIBLE_DEVICES")!="0,1,2,3,4,5,6,7"):
            raise ValueError("eight admitted A100 devices required")
        def emit(name: str, report: dict[str,Any]) -> None:
            original.write_new(output/"reports"/(name+".json"),{"schema_version":SCHEMA,"report":report,**FLAGS})
            print(hash_json(report),name,report["passed"],flush=True)
        outcome=evaluate_matrix(policy,emit,progress)
        validate_matrix_records(outcome["records"],policy)
        if (source_index()!=sources or load_policy()!=policy or original.verify_leases(os.environ)!=leases
                or admission(args.canonical_qualified_done,args.capacity_v7_failed)!=proof):
            raise ValueError("VJP source/policy/leases/prior evidence drifted")
        hashes={f"configuration-{i:02d}.json":sha(output/"reports"/f"configuration-{i:02d}.json") for i in range(16)}
        result={**reserved,"status":STATUS,"finished":time.time(),"matrix":outcome,
                "reports_sha256":hashes,"reservation_sha256":sha(output/"RESERVED.json")}
        original.write_new(output/"RESULT.json",result)
        original.write_new(output/"DONE.json",{"schema_version":SCHEMA,"status":STATUS,
            "all_predeclared_configurations_passed":True,"result_sha256":sha(output/"RESULT.json"),
            "reservation_sha256":sha(output/"RESERVED.json"),"reports_sha256":hashes,
            "policy_sha256":hash_json(policy),"source_sha256":sources,"finished":time.time(),**FLAGS})
    except BaseException as exc:
        original.write_new(output/"PARTIAL.json",{"schema_version":SCHEMA,"progress":progress,**FLAGS})
        original.write_new(output/"FAILED.json",{"schema_version":SCHEMA,"status":"failed","finished":time.time(),
            "error_type":type(exc).__name__,"error_sha256":hashlib.sha256(str(exc).encode()).hexdigest(),
            "partial_sha256":sha(output/"PARTIAL.json"),"reservation_sha256":sha(output/"RESERVED.json"),**FLAGS})
        raise


if __name__ == "__main__":
    main()
