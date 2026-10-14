#!/usr/bin/env python3
"""Qualify a new fixed-block numerical method; never relabel legacy failures.

The full-graph reference below implements the declared 1,024-row formula
independently. It does not call canonical_mapper or the v2 cache builder.
Only random tiny models and public scripted tensors are used.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import canonical_mapper  # noqa: E402
import canonical_qualification_runner as prior  # noqa: E402
import long_context_runtime_v2 as runtime  # noqa: E402
import numerical_qualification_runner as legacy  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

original, diagnostic, training = legacy.original, legacy.diagnostic, legacy.training
SCHEMA = "long-context-canonical-qualification/v2"
POLICY_PATH = HERE / "canonical_qualification_policy_v2.json"
POLICY_SHA256 = "71d84212e2e7b71cdb902f08fa8533981c66e9304503a1fa94e2b300c34251f3"
BLOCK_TOKENS = 1024
METHOD_SOURCE_SHA256 = {
    "canonical_mapper.py": "986de00fe88b40fa877a22658ac3bfb3be717fa048e8d845bbf0b0dc934d45dd",
    "long_context_runtime_v2.py": "10ed1dba10a61a3df2e3a45f2b3eefcdd914ee55754c325dd9ae190c70eeb9a6",
}
FLAGS = {**legacy.FLAGS, "canonical_method_only": True, "legacy_parity_claimed": False,
         "legacy_failed_qualification_preserved": True, "prior_canonical_failure_preserved": True,
         "reference_tie_subgradient_corrected": True}
sha = legacy.sha


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_policy(path: Path = POLICY_PATH) -> dict[str, Any]:
    if sha(path) != POLICY_SHA256:
        raise ValueError("canonical prospective policy hash differs")
    policy = read(path)
    if (policy["schema_version"] != "long-context-canonical-qualification-policy/v2"
            or policy["canonical_block"]["tokens"] != BLOCK_TOKENS
            or policy["qualification"]["gradient_relative_l2_max"] != 0.02
            or policy["qualification"]["adamw_update_relative_l2_max"] != 0.03
            or len(legacy.matrix(policy)) != 12
            or policy["reference_subgradient"]["operation"] != "negative_logits.max(dim=-1).values"
            or policy["reference_subgradient"]["production_runtime_or_objective_changed"] is not False):
        raise ValueError("canonical block/matrix/original norm bounds differ")
    if sha(HERE / "NUMERICAL-METHOD-v2.md") != policy["method_amendment_sha256"]:
        raise ValueError("canonical method amendment differs")
    return policy


def source_index(policy: dict[str, Any]) -> dict[str, dict[str, str]]:
    sources = legacy.source_index()
    if {name: item["sha256"] for name, item in sources.items()} != policy["legacy_failure"]["source_sha256"]:
        raise ValueError("immutable legacy dependency source differs")
    for module in (canonical_mapper, runtime):
        if not isinstance(module.__file__, str):
            raise ValueError("canonical runtime/mapper lacks a concrete source origin")
        path = Path(module.__file__).resolve()
        if path != HERE / path.name or sha(path) != METHOD_SOURCE_SHA256.get(path.name):
            raise ValueError("canonical runtime/mapper source origin or bytes differ")
        sources[path.name] = {"path": str(path), "sha256": sha(path)}
    if canonical_mapper.CANONICAL_TOKEN_BLOCK != BLOCK_TOKENS:
        raise ValueError("production canonical block differs")
    prior_files = ("canonical_qualification_runner.py", "canonical_qualification_policy.json")
    if not isinstance(prior.__file__, str) or Path(prior.__file__).resolve() != HERE / prior_files[0]:
        raise ValueError("prior canonical source origin differs")
    for name in prior_files:
        path = HERE / name
        if sha(path) != policy["prior_canonical_failure"]["source_sha256"].get(name):
            raise ValueError("prior canonical source bytes differ")
        sources[name] = {"path": str(path), "sha256": sha(path)}
    for name, expected in policy["reference_subgradient"]["historical_source_sha256"].items():
        path = HERE / name
        if path.is_symlink() or not path.is_file() or sha(path) != expected:
            raise ValueError("historical objective/tie test source bytes differ")
        sources[name] = {"path": str(path), "sha256": sha(path)}
    for path in (Path(__file__).resolve(), POLICY_PATH, HERE / "NUMERICAL-METHOD-v2.md"):
        sources[path.name] = {"path": str(path), "sha256": sha(path)}
    return sources


def load_legacy_failure(path: Path, policy: dict[str, Any]) -> dict[str, Any]:
    """Read and bind every historical report; a failed run supplies no admission."""
    contract = policy["legacy_failure"]
    folder = path.parent
    if path.name != "FAILED.json" or any((folder / name).exists() for name in ("DONE.json", "RESULT.json")):
        raise ValueError("legacy evidence must remain a failed, unaccepted run")
    expected_files = {"FAILED.json", "PARTIAL.json", "RESERVED.json"} | {f"reports/configuration-{i:02d}.json" for i in range(12)}
    if set(contract["artifact_sha256"]) != expected_files:
        raise ValueError("legacy failure must bind all fifteen artifacts")
    for name, expected in contract["artifact_sha256"].items():
        artifact = folder / name
        if artifact.is_symlink() or not artifact.is_file() or sha(artifact) != expected:
            raise ValueError("legacy failed artifact bytes differ")
    failed, partial, reserved = (read(folder / name) for name in ("FAILED.json", "PARTIAL.json", "RESERVED.json"))
    if (sha(path) != contract["failed_sha256"] or failed.get("schema_version") != legacy.SCHEMA
            or failed.get("status") != "failed" or partial.get("status") != "partial"
            or failed.get("partial_sha256") != sha(folder / "PARTIAL.json")
            or failed.get("reservation_sha256") != sha(folder / "RESERVED.json")
            or reserved.get("status") != "reserved" or reserved.get("machine_sha256") != original.MACHINE_SHA256
            or hash_json(reserved.get("policy")) != hash_json(legacy.load_policy())
            or partial.get("policy") != reserved["policy"]
            or {name: value["sha256"] for name, value in reserved.get("source_sha256", {}).items()} != contract["source_sha256"]):
        raise ValueError("legacy failed terminal/source/policy chain differs")
    if (type(reserved.get("started")) not in (int, float) or type(failed.get("finished")) not in (int, float)
            or not math.isfinite(reserved["started"]) or not math.isfinite(failed["finished"])
            or reserved["started"] > failed["finished"]):
        raise ValueError("legacy failure chronology differs")
    records = [read(folder / f"reports/configuration-{i:02d}.json") for i in range(12)]
    outcomes = []
    for config, wrapped in zip(legacy.matrix(policy), records, strict=True):
        report = wrapped["report"]
        if wrapped.get("schema_version") != legacy.SCHEMA or hash_json(report.get("config")) != hash_json(config):
            raise ValueError("legacy failure configuration product differs")
        fp32, bf16 = report["fp32"], report["bf16"]
        passed = (legacy.strict_original_pass(fp32["fresh_full_control"])
                  and legacy.strict_original_pass(fp32["streamed_vs_fresh_full"])
                  and legacy.strict_original_pass(bf16["fresh_full_control"])
                  and legacy.global_norm_pass(bf16["streamed_vs_fresh_full"], reserved["policy"]))
        if report.get("passed") is not passed:
            raise ValueError("legacy failed outcome disagrees with its raw observations")
        outcomes.append({"config": config, "passed": passed})
    rejected = [index for index, outcome in enumerate(outcomes) if not outcome["passed"]]
    if (rejected != contract["expected_failed_configurations"] or sum(row["passed"] for row in outcomes) != 10
            or partial["progress"]["completed_configurations"] != outcomes):
        raise ValueError("legacy failed 10/12 conclusion changed")
    return {"failed_path": str(path.resolve()), "failed_sha256": sha(path), "artifact_sha256": contract["artifact_sha256"],
            "source_sha256": contract["source_sha256"], "finished": failed["finished"],
            "passed_configurations": 10, "failed_configuration_indices": rejected,
            "accepted_for_training_or_capacity": False}


def load_prior_canonical_failure(path: Path, policy: dict[str, Any], old_failure: dict[str, Any]) -> dict[str, Any]:
    """Preserve and independently recount the complete failed v1 comparison."""
    contract = policy["prior_canonical_failure"]
    folder = path.parent
    names = {"FAILED.json", "PARTIAL.json", "RESERVED.json"} | {f"reports/configuration-{index:02d}.json" for index in range(12)}
    if (path.name != "FAILED.json" or set(contract["artifact_sha256"]) != names
            or any((folder / name).exists() for name in ("DONE.json", "RESULT.json"))):
        raise ValueError("prior canonical evidence must remain a complete failed run")
    for name, expected in contract["artifact_sha256"].items():
        artifact = folder / name
        if artifact.is_symlink() or not artifact.is_file() or sha(artifact) != expected:
            raise ValueError("prior canonical failed artifact bytes differ")
    failed, partial, reserved = (read(folder / name) for name in ("FAILED.json", "PARTIAL.json", "RESERVED.json"))
    if (sha(path) != contract["failed_sha256"] or failed.get("status") != "failed" or partial.get("status") != "partial"
            or reserved.get("status") != "reserved" or reserved.get("machine_sha256") != original.MACHINE_SHA256
            or failed.get("partial_sha256") != sha(folder / "PARTIAL.json")
            or failed.get("reservation_sha256") != sha(folder / "RESERVED.json")
            or reserved.get("policy_sha256") != contract["policy_sha256"]
            or partial.get("policy_sha256") != contract["policy_sha256"]
            or hash_json(reserved.get("policy")) != hash_json(prior.load_policy())
            or {name: item["sha256"] for name, item in reserved.get("source_sha256", {}).items()} != contract["source_sha256"]):
        raise ValueError("prior canonical failure source/policy/terminal chain differs")
    for record in (failed, partial, reserved):
        if record.get("schema_version") != prior.SCHEMA or any(record.get(key) is not value for key, value in prior.FLAGS.items()):
            raise ValueError("prior canonical failure schema or scope differs")
    # Absolute host paths are provenance, not a reason to rewrite retrieved evidence locally.
    for prior_binding in (reserved.get("legacy_failure"), partial.get("legacy_failure")):
        if not isinstance(prior_binding, dict) or any(prior_binding.get(key) != value for key, value in old_failure.items() if key != "failed_path"):
            raise ValueError("prior canonical failure lost original legacy failure")
    outcomes, rejected = [], []
    for index, config in enumerate(legacy.matrix(policy)):
        wrapper = read(folder / f"reports/configuration-{index:02d}.json")
        if wrapper.get("schema_version") != prior.SCHEMA or any(wrapper.get(key) is not value for key, value in prior.FLAGS.items()):
            raise ValueError("prior canonical report schema or scope differs")
        report = wrapper["report"]
        if hash_json(report.get("config")) != hash_json(config):
            raise ValueError("prior canonical matrix order differs")
        fp32, bf16 = report["fp32"], report["bf16"]
        expected = {
            "gpu_fp32_mathematical_parity_passed": legacy.strict_original_pass(fp32["fresh_full_control"]) and legacy.strict_original_pass(fp32["streamed_vs_fresh_full"]),
            "bf16_fresh_full_control_passed": legacy.strict_original_pass(bf16["fresh_full_control"]),
            "bf16_numerical_qualification_passed": legacy.global_norm_pass(bf16["streamed_vs_fresh_full"], policy),
            "strict_capture_cache_checks_passed": all(legacy.capture_checks_pass(value["capture_checks"]) and prior.cache_checks_pass(value["cache_checks"]) for value in (fp32, bf16)),
        }
        passed = all(expected.values())
        if report.get("passed") is not passed or any(report.get(key) is not value for key, value in expected.items()):
            raise ValueError("prior canonical raw criterion recount differs")
        outcomes.append({"config": config, "passed": passed})
        if not passed:
            rejected.append(index)
    times = [old_failure["finished"], reserved.get("started"), failed.get("finished")]
    if (any(type(value) not in (int, float) or not math.isfinite(value) for value in times) or times != sorted(times)
            or partial.get("progress", {}).get("completed_configurations") != outcomes
            or rejected != contract["expected_failed_configurations"]
            or len(outcomes) - len(rejected) != contract["expected_passed_configurations"]):
        raise ValueError("prior canonical failure completeness or chronology differs")
    return {"failed_path": str(path), "failed_sha256": sha(path), "artifact_sha256": contract["artifact_sha256"],
        "source_sha256": contract["source_sha256"], "finished": failed["finished"],
        "failed_configuration_indices": rejected, "passed_configurations": len(outcomes) - len(rejected),
        "accepted_for_training_or_capacity": False, "reference_subgradient_corrected_in_successor": True}


def reference_prediction(mapper: Any, source: torch.Tensor) -> torch.Tensor:
    """Independent full graph with fixed row geometry; never call production prediction."""
    if (source.ndim != 3 or source.shape[1] < 1 or source.device.type != "cpu"
            or source.dtype != torch.bfloat16 or source.requires_grad or not bool(torch.isfinite(source).all())):
        raise ValueError("reference needs detached finite CPU BF16 source capture")
    if source.shape[-1] * 2 != mapper.weight.shape[1]:
        raise ValueError("reference source feature width differs")
    layers = []
    for layer in range(mapper.weight.shape[0]):
        selected = int(mapper.selected[layer])
        if not 0 <= selected < source.shape[0]:
            raise ValueError("reference selected source layer is absent")
        blocks = []
        for start in range(0, source.shape[1], BLOCK_TOKENS):
            valid = min(BLOCK_TOKENS, source.shape[1] - start)
            raw = torch.zeros(BLOCK_TOKENS, mapper.weight.shape[1], dtype=torch.bfloat16, device="cpu")
            raw[:valid, :source.shape[-1]] = source[selected, start:start + valid]
            raw[:valid, source.shape[-1]:] = source[0, start:start + valid]
            features = raw.to(device=mapper.weight.device, dtype=torch.float32)
            normalized = (features - mapper.x_mean[layer]) / mapper.x_scale[layer]
            affine = torch.matmul(normalized, mapper.weight[layer]) + mapper.bias[layer]
            residual = torch.matmul(F.silu(torch.matmul(normalized, mapper.down[layer])), mapper.up[layer])
            prediction = ((affine + residual) * mapper.y_scale[layer] + mapper.y_mean[layer]).float()
            blocks.append(prediction[:valid])
        layers.append(torch.cat(blocks, dim=0))
    return torch.stack(layers)


def reference_update(mapper: Any, target: Any, captures: Any, groups: Any,
                     optimizer: Any) -> dict[str, float]:
    """Full independent prediction/cache graph per question, with identical normalization."""
    if len(captures) != 4 or len(groups) != 4 or any(len(group) != 8 for group in groups):
        raise ValueError("reference requires four contexts and thirty-two serial questions")
    optimizer.zero_grad(set_to_none=True)
    device = mapper.weight.device
    target_device = original.cache_module._model_input_device(target)
    totals = {"ce": 0.0, "mse": 0.0, "hinge": 0.0}
    supervised = 0
    for capture, questions in zip(captures, groups, strict=True):
        prediction = reference_prediction(mapper, capture["source"])
        mse = ((prediction - capture["target"].to(device=device, dtype=torch.float32)) / mapper.y_scale).square().mean()
        if not bool(torch.isfinite(mse)):
            raise FloatingPointError("reference cache MSE is nonfinite")
        totals["mse"] += 0.25 * float(mse.detach())
        (0.25 * 0.05 * mse).backward()
        del prediction, mse
        for question in questions:
            labels = question.labels.to(target_device)
            input_ids = question.input_ids.to(target_device)
            mask = question.attention_mask.to(target_device)
            if labels.shape != input_ids.shape or labels.shape[0] != 1 or int((labels != -100).sum()) != 2:
                raise ValueError("reference requires exactly one answer/EOS supervised pair")
            first = int(torch.nonzero(labels[0] != -100)[0])
            eos_value = target.generation_config.eos_token_id
            eos = eos_value[0] if isinstance(eos_value, list) else eos_value
            if labels[0, first:].tolist() != [question.gold_token, eos] or input_ids[0, -1].item() != question.gold_token:
                raise ValueError("reference supervised answer/EOS boundary differs")
            supervised += 2
            prediction = reference_prediction(mapper, capture["source"])
            cache = original.cache_module.build_cache_from_content(prediction, target, batch_size=1)
            full_mask = torch.cat((mask.new_ones((1, prediction.shape[1])), mask), dim=-1)
            output = target(input_ids=input_ids, attention_mask=full_mask, past_key_values=cache,
                            use_cache=False, logits_to_keep=input_ids.shape[1] - first)
            logits = output.logits.float()
            answers = labels[:, first:].to(logits.device)
            if logits.shape[:2] != answers.shape:
                raise ValueError("reference logits do not match answer/EOS positions")
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), answers.reshape(-1), reduction="sum") / 16
            hinge = torch.relu(1.0 - (logits[0, 0, question.gold_token]
                                    - logits[0, 0, list(question.negative_tokens)].max(dim=-1).values)) / 8
            loss = 0.25 * (ce.to(device) + 0.1 * hinge.to(device))
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("reference objective is nonfinite")
            totals["ce"] += 0.25 * float(ce.detach())
            totals["hinge"] += 0.25 * float(hinge.detach())
            loss.backward()
            del prediction, cache, full_mask, output, logits, answers, ce, hinge, loss
    if supervised != 64:
        raise ValueError("reference did not process all sixty-four supervised tokens")
    norm = torch.nn.utils.clip_grad_norm_([mapper.down, mapper.up], 1.0, error_if_nonfinite=True)
    optimizer.step()
    return {**totals, "gradient_norm": float(norm), "loss": totals["ce"] + 0.05 * totals["mse"] + 0.1 * totals["hinge"]}


def update_variant(mapper: Any, target: Any, captures: Any, groups: Any, *, streamed: bool, chunk_tokens: int) -> dict[str, Any]:
    initial = {name: value.detach().cpu().clone() for name, value in mapper.state_dict().items()}
    optimizer = original.RecordingAdamW([mapper.down, mapper.up], **original.OPTIMIZER)
    if streamed:
        result = runtime.streamed_four_context_update(mapper, target, captures, groups, optimizer,
            token_chunk_size=chunk_tokens, mse_weight=0.05, margin_weight=0.1, margin=1.0,
            gradient_clip=1.0, use_checkpoint=True)
        if (result.contexts, result.questions, result.supervised_tokens) != (4, 32, 64):
            raise ValueError("streamed objective product differs")
        metrics = {key: value for key, value in asdict(result).items() if key in legacy.EXPECTED_OBJECTIVE_METRICS}
    else:
        metrics = reference_update(mapper, target, captures, groups, optimizer)
    if any(not math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("canonical variant metrics are nonfinite")
    frozen_before = {name: original.tensor_hash(value) for name, value in initial.items() if name not in {"down", "up"}}
    frozen_after = {name: original.tensor_hash(value) for name, value in mapper.state_dict().items() if name not in {"down", "up"}}
    if frozen_before != frozen_after or any(parameter.grad is not None for parameter in mapper.parameters() if not parameter.requires_grad):
        raise AssertionError("frozen canonical mapper state changed")
    return {"metrics": metrics, "gradients": dict(zip(("down", "up"), optimizer.recorded_gradients, strict=True)),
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


def cache_checks_pass(reports: Any) -> bool:
    if not isinstance(reports, list) or len(reports) != 4:
        return False
    for index, report in enumerate(reports):
        if type(report.get("context")) is not int or report["context"] != index or set(report.get("layers", {})) != {"0", "1"}:
            return False
        for layer in report["layers"].values():
            if set(layer) != {"key", "value"} or not all(legacy.strict_crossing_leaf_passes(value, "cache") for value in layer.values()):
                return False
    return True


@torch.no_grad()
def compare_captures(source: Any, target: Any) -> tuple[list[dict[str, torch.Tensor]], list[dict[str, Any]]]:
    """Exercise v2 capture against native unrotation and independent dense alignment."""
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
        with original.forbid_dense_alignment():
            capture = runtime.capture_training_pair_cpu(source, target, source_ids, target_ids, plan,
                                                        token_chunk_size=original.CHUNK_TOKENS)
        if any(value.device.type != "cpu" or value.dtype != torch.bfloat16 or value.requires_grad for value in capture.values()):
            raise ValueError("v2 capture dtype/device/detachment differs")
        reports.append({"context": context, "source_tokens": len(source_offsets), "target_tokens": tokens,
            "sparse_edges": plan.weight.numel(), "source": original.compare(capture["source"], reference_source, "capture"),
            "target": original.compare(capture["target"], reference_target, "capture"),
            "capture_sha256": {key: original.tensor_hash(value) for key, value in capture.items()},
            "source_sparse_no_dense_verified": True, "actual_v2_capture_exercised": True})
        captures.append(capture)
    return captures, reports


def evaluate_configuration(config: dict[str, Any], policy: dict[str, Any], *, fp32: bool) -> dict[str, Any]:
    seed, prefixes, chunk = config["seed"], config["prefix_tokens"], config["chunk_tokens"]
    with legacy.configured_original(seed, prefixes, chunk):
        source, target = legacy.fresh_models(seed, fp32=fp32)
        before = legacy.frozen_hashes(source, target)
        placement = original.placement(target, require_cuda=True)
        captures, capture_checks = compare_captures(source, target)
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
        return {"config": config, "precision": "fp32" if fp32 else "bf16", "canonical_block_tokens": BLOCK_TOKENS,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-failed", type=Path, required=True)
    parser.add_argument("--prior-canonical-failed", type=Path, required=True)
    args = parser.parse_args()
    policy = load_policy()
    sources = source_index(policy)
    old_failure = load_legacy_failure(args.legacy_failed, policy)
    prior_failure = load_prior_canonical_failure(args.prior_canonical_failed, policy, old_failure)
    if torch.cuda.is_initialized() or sha(Path("/etc/machine-id")) != original.MACHINE_SHA256:
        raise ValueError("canonical qualification requires original A100 host before CUDA")
    if any(not Path(value["path"]).is_relative_to(original.ROOT) for value in sources.values()):
        raise ValueError("canonical qualification sources must originate in campaign root")
    leases = original.verify_leases(os.environ)
    output = original.validate_output(args.output)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0,1,2,3,4,5,6,7"):
        raise ValueError("physical CUDA numbering must remain 0..7")
    versions = training.verify_runtime_versions()
    numerical = training.configure_numerical_policy()
    output.mkdir()
    reservation = {"schema_version": SCHEMA, "status": "reserved", "started": time.time(),
        "machine_sha256": original.MACHINE_SHA256, "policy": policy, "policy_sha256": POLICY_SHA256,
        "legacy_failure": old_failure, "prior_canonical_failure": prior_failure, "source_sha256": sources, "leases": leases, "runtime": versions,
        "numerical_policy": numerical, "reference_source_sha256": sha(Path(__file__)), **FLAGS}
    original.write_new(output / "RESERVED.json", reservation)
    reports = output / "reports"
    reports.mkdir()
    progress: dict[str, Any] = {"stage": "device_admission", "completed_configurations": []}
    try:
        if prior_failure["finished"] > reservation["started"]:
            raise ValueError("canonical reservation predates prior canonical failure")
        if torch.cuda.device_count() != 8 or any("A100" not in torch.cuda.get_device_name(index) for index in range(8)):
            raise ValueError("eight admitted A100 devices required")
        def emit(name: str, report: dict[str, Any]) -> None:
            original.write_new(reports / f"{name}.json", {"schema_version": SCHEMA, "report": report, **FLAGS})
        outcome = evaluate_matrix(policy, emit, progress)
        if not outcome["all_predeclared_configurations_passed"]:
            raise AssertionError("one or more predeclared canonical configurations failed")
        if (source_index(policy) != sources or original.verify_leases(os.environ) != leases or load_legacy_failure(args.legacy_failed, policy) != old_failure
                or load_prior_canonical_failure(args.prior_canonical_failed, policy, old_failure) != prior_failure):
            raise AssertionError("canonical source/lease/legacy evidence changed")
        report_hashes = {f"configuration-{index:02d}.json": sha(reports / f"configuration-{index:02d}.json") for index in range(12)}
        result = {**reservation, "status": "qualified_canonical_one_step_numerically", "finished": time.time(),
            "matrix": outcome, "reports_sha256": report_hashes, "reservation_sha256": sha(output / "RESERVED.json")}
        original.write_new(output / "RESULT.json", result)
        original.write_new(output / "DONE.json", {"schema_version": SCHEMA, "status": "qualified_canonical_one_step_numerically",
            "all_predeclared_configurations_passed": True, "result_sha256": sha(output / "RESULT.json"),
            "reservation_sha256": sha(output / "RESERVED.json"), "reports_sha256": report_hashes,
            "policy_sha256": POLICY_SHA256, "source_sha256": sources, "finished": time.time(), **FLAGS})
    except BaseException as exc:
        original.write_new(output / "PARTIAL.json", {"schema_version": SCHEMA, "status": "partial", "progress": progress,
            "policy_sha256": POLICY_SHA256, "legacy_failure": old_failure, "prior_canonical_failure": prior_failure, **FLAGS})
        original.write_new(output / "FAILED.json", {"schema_version": SCHEMA, "status": "failed", "finished": time.time(),
            "error_type": type(exc).__name__, "error_sha256": hashlib.sha256(str(exc).encode()).hexdigest(),
            "partial_sha256": sha(output / "PARTIAL.json"), "reservation_sha256": sha(output / "RESERVED.json"), **FLAGS})
        raise


if __name__ == "__main__":
    main()
