#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""Frozen TinyLlama→Qwen benign-length generalization diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_PROTOCOL = HERE / "protocol.json"
ARMS: tuple[str, ...] = (
    "native", "mapped", "no_context", "targetzero", "sourcezero", "wrongsource"
)
COLORS = ("red", "blue", "green", "yellow", "white", "black", "purple", "orange")
NAMES = (
    "cedar", "maple", "pine", "oak", "elm", "birch", "ash", "willow",
    "rose", "lily", "daisy", "iris", "tulip", "poppy", "violet", "fern",
    "eagle", "robin", "swan", "raven", "hawk", "dove", "owl", "finch",
)
FILLER = "Neutral archive filler sentence without relevant facts."
SYSTEM = "Use the supplied box records. Answer each question with only the color, no explanation."
ASSISTANT = "I will use these records."
V8_BEST_SHA256 = "9abcc5dec735d82cff0f226833657272daddda35acecb28b24d8164b488455ad"
EXPECTED_IMPLEMENTATION = {
    "execution-source.py": "1349c9239181f8c5f4dd40df1370268f6f1a7659094d8e9b893f2b0ab191ae73",
    "execution-alignment.py": "bad4875b73f36da606e8fc2e037740bf1d9e918fe1b7d1cd016649cfa7bc900e",
    "execution-training.py": "1930673d7430f5f818bdf00a8a88591aa31265b2373e0bb9907e8e36a9c6ed29",
    "execution-transport.py": "c21001fccb4a1e3c2839d6bb1d3bbf31fe1ce334a7bd5dcbebd6950b944eba20",
}


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def chat_parts(tokenizer: Any, document: str, question: str) -> tuple[str, str, str]:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": document},
        {"role": "assistant", "content": ASSISTANT},
    ]
    prefix = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    query = {"role": "user", "content": question}
    whole = tokenizer.apply_chat_template(
        messages + [query], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if not whole.startswith(prefix):
        raise ValueError("target chat template changed before the question")
    empty = tokenizer.apply_chat_template(
        [messages[0], query], tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    return prefix, whole[len(prefix):], empty


def document_with_filler(
    facts: list[tuple[str, str]], filler_count: int, placement: str
) -> str:
    records = [f"The {name} box is {color}." for name, color in facts]
    fillers = [FILLER] * filler_count
    if placement == "before":
        lines = fillers + records
    elif placement == "after":
        lines = records + fillers
    elif placement == "between":
        gaps: list[list[str]] = [[] for _ in range(len(records) - 1)]
        for index, filler in enumerate(fillers):
            gaps[index % len(gaps)].append(filler)
        lines = []
        for index, record in enumerate(records):
            lines.append(record)
            if index < len(gaps):
                lines.extend(gaps[index])
    else:
        raise ValueError("unknown filler placement")
    return "Box records:\n" + "\n".join(lines)


def balanced_arm_orders(count: int, seed: int) -> list[list[str]]:
    rng = random.Random(seed)
    orders: list[list[str]] = []
    while len(orders) < count:
        block = list(ARMS)
        rng.shuffle(block)
        rotations = list(range(len(ARMS)))
        rng.shuffle(rotations)
        for rotation in rotations:
            orders.append(block[rotation:] + block[:rotation])
            if len(orders) == count:
                break
    return orders


def _target_prefix_length(tokenizer: Any, facts: list[tuple[str, str]], count: int,
                          placement: str, question: str) -> int:
    document = document_with_filler(facts, count, placement)
    prefix, _, _ = chat_parts(tokenizer, document, question)
    return len(tokenizer.encode(prefix, add_special_tokens=False))


def calibrated_filler_count(
    tokenizer: Any,
    facts: list[tuple[str, str]],
    placement: str,
    question: str,
    target_tokens: int,
) -> int:
    low, high = 0, 1
    while _target_prefix_length(tokenizer, facts, high, placement, question) < target_tokens:
        high *= 2
        if high > 4096:
            raise ValueError("filler calibration did not converge")
    while low + 1 < high:
        middle = (low + high) // 2
        if _target_prefix_length(tokenizer, facts, middle, placement, question) < target_tokens:
            low = middle
        else:
            high = middle
    return min(
        (low, high),
        key=lambda count: abs(
            _target_prefix_length(tokenizer, facts, count, placement, question)
            - target_tokens
        ),
    )


def make_frozen_cases(
    source_tokenizer: Any,
    target_tokenizer: Any,
    *,
    seed: int,
    per_bucket: int,
    bucket_targets: list[int],
    warmup: bool = False,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    bases: list[tuple[list[tuple[str, str]], int]] = []
    for index in range(per_bucket):
        names = rng.sample(NAMES, 8)
        query = index % 8
        colors = [rng.choice(COLORS) for _ in names]
        colors[query] = COLORS[index % len(COLORS)]
        if len(set(colors)) == 1:
            colors[(query + 1) % 8] = COLORS[(index + 1) % len(COLORS)]
        bases.append((list(zip(names, colors, strict=True)), query))

    cases: list[dict[str, Any]] = []
    for bucket_index, target_tokens in enumerate(bucket_targets):
        orders = balanced_arm_orders(per_bucket, seed + 1000 + bucket_index)
        for base_index, (facts, query) in enumerate(bases):
            placement = ("before", "after", "between")[(base_index + bucket_index) % 3]
            question = f"What color is the {facts[query][0]} box?"
            filler_count = calibrated_filler_count(
                target_tokenizer, facts, placement, question, target_tokens
            )
            document = document_with_filler(facts, filler_count, placement)
            prefix, suffix, empty = chat_parts(target_tokenizer, document, question)
            wrong_facts = facts.copy()
            wrong_index = next(
                index for index, (_, color) in enumerate(facts)
                if index != query and color != facts[query][1]
            )
            wrong_facts[query], wrong_facts[wrong_index] = (
                (wrong_facts[query][0], wrong_facts[wrong_index][1]),
                (wrong_facts[wrong_index][0], wrong_facts[query][1]),
            )
            wrong_document = document_with_filler(wrong_facts, filler_count, placement)
            wrong_prefix, wrong_suffix, _ = chat_parts(
                target_tokenizer, wrong_document, question
            )
            if wrong_suffix != suffix:
                raise ValueError("counterfactual changed the question suffix")
            case = {
                "id": f"{'warmup' if warmup else 'test'}-{target_tokens}-{base_index:02d}",
                "pair_id": f"{'warmup' if warmup else 'test'}-{base_index:02d}",
                "bucket_target_tokens": target_tokens,
                "prefix": prefix,
                "suffix": suffix,
                "empty": empty,
                "answer": facts[query][1],
                "wrong_prefix": wrong_prefix,
                "wrong_answer": wrong_facts[query][1],
                "query_record_index": query,
                "filler_placement": placement,
                "filler_count": filler_count,
                "facts": [{"name": name, "color": color} for name, color in facts],
                "arm_order": orders[base_index],
            }
            case["token_audit"] = audit_case(
                case, source_tokenizer, target_tokenizer, enforce_limit=True
            )
            cases.append(case)
    return cases


def audit_case(
    case: dict[str, Any], source_tokenizer: Any, target_tokenizer: Any,
    *, enforce_limit: bool,
) -> dict[str, int]:
    result: dict[str, int] = {}
    for label, tokenizer in (("source", source_tokenizer), ("target", target_tokenizer)):
        prefix = tokenizer.encode(case["prefix"], add_special_tokens=False)
        suffix = tokenizer.encode(case["suffix"], add_special_tokens=False)
        whole = tokenizer.encode(case["prefix"] + case["suffix"], add_special_tokens=False)
        wrong = tokenizer.encode(case["wrong_prefix"], add_special_tokens=False)
        if label == "target" and prefix + suffix != whole:
            raise ValueError(f"{case['id']} crosses the {label} prefix/question boundary")
        if len(wrong) != len(prefix):
            raise ValueError(f"{case['id']} counterfactual changes {label} geometry")
        result[f"{label}_prefix_tokens"] = len(prefix)
        result[f"{label}_suffix_tokens"] = len(suffix)
        result[f"{label}_total_tokens"] = len(whole)
    answer_ids = target_tokenizer.encode(case["answer"], add_special_tokens=False)
    if len(answer_ids) != 1:
        raise ValueError(f"{case['id']} answer is not one target token")
    result["target_answer_tokens"] = len(answer_ids)
    if enforce_limit and result["source_total_tokens"] > 2048:
        raise ValueError(f"{case['id']} exceeds TinyLlama's 2048-token limit")
    return result


def validate_protocol(protocol: dict[str, Any], root: Path = ROOT) -> None:
    if protocol.get("schema") != "cross-family-length-sweep/v1":
        raise ValueError("unexpected protocol schema")
    if protocol.get("quality_certified") is not False or protocol.get("training_allowed") is not False:
        raise ValueError("diagnostic protocol must remain uncertified and frozen")
    checkpoint = resolve(root, protocol["checkpoint"]["path"])
    if (
        protocol["checkpoint"].get("sha256") != V8_BEST_SHA256
        or protocol["checkpoint"].get("step") != 512
        or file_sha(checkpoint) != V8_BEST_SHA256
    ):
        raise ValueError("checkpoint hash differs from frozen v8 best")
    observed_implementation = {
        Path(binding["path"]).name: binding["sha256"]
        for binding in protocol["implementation_files"]
    }
    if observed_implementation != EXPECTED_IMPLEMENTATION:
        raise ValueError("protocol does not name the reviewed original implementation")
    for binding in protocol["implementation_files"]:
        path = resolve(root, binding["path"])
        if file_sha(path) != binding["sha256"]:
            raise ValueError(f"implementation source changed: {binding['path']}")
    for binding in protocol["translator_training_bindings"]:
        path = resolve(root, binding["path"])
        if file_sha(path) != binding["sha256"]:
            raise ValueError(f"translator train/dev binding changed: {binding['path']}")
        if path.name == "selection.json":
            selection = json.loads(path.read_text())
            if selection.get("step") != 512:
                raise ValueError("v8 selection provenance does not name step 512")
    for model in protocol["models"].values():
        model_root = Path(model["path"])
        if (
            file_sha(model_root / "config.json") != model["config_sha256"]
            or file_sha(model_root / "tokenizer.json") != model["tokenizer_sha256"]
        ):
            raise ValueError("model config or tokenizer differs from frozen binding")
    if canonical_sha(protocol["cases"]) != protocol["cases_sha256"]:
        raise ValueError("frozen case digest mismatch")
    if canonical_sha(protocol["warmups"]) != protocol["warmups_sha256"]:
        raise ValueError("frozen warmup digest mismatch")
    if len(protocol["cases"]) != 64 or len(protocol["warmups"]) != 4:
        raise ValueError("protocol must contain 64 cases and four excluded warmups")


def load_tokenizers(protocol: dict[str, Any]) -> tuple[Any, Any]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer

    source = AutoTokenizer.from_pretrained(
        protocol["models"]["source"]["path"], use_fast=True,
        local_files_only=True, trust_remote_code=False,
    )
    target = AutoTokenizer.from_pretrained(
        protocol["models"]["target"]["path"], use_fast=True,
        local_files_only=True, trust_remote_code=False,
    )
    return source, target


def audit_protocol_cases(
    protocol: dict[str, Any], source_tokenizer: Any, target_tokenizer: Any
) -> dict[str, Any]:
    rows = []
    for case in protocol["cases"] + protocol["warmups"]:
        observed = audit_case(case, source_tokenizer, target_tokenizer, enforce_limit=True)
        if observed != case["token_audit"]:
            raise ValueError(f"token audit changed for {case['id']}")
        rows.append({"id": case["id"], **observed})
    counts: dict[str, int] = {}
    for case in protocol["cases"]:
        key = str(case["bucket_target_tokens"])
        counts[key] = counts.get(key, 0) + 1
    if counts != {"90": 16, "256": 16, "512": 16, "1024": 16}:
        raise ValueError("length buckets are not balanced")
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for case in protocol["cases"]:
        by_pair.setdefault(case["pair_id"], []).append(case)
    if len(by_pair) != 16 or any(len(group) != 4 for group in by_pair.values()):
        raise ValueError("protocol does not contain 16 four-length paired probes")
    for group in by_pair.values():
        signature = {
            canonical_sha({
                "facts": case["facts"],
                "query_record_index": case["query_record_index"],
                "answer": case["answer"],
            })
            for case in group
        }
        if len(signature) != 1:
            raise ValueError("paired length probes changed facts or the query")
    for target in (90, 256, 512, 1024):
        bucket = [case for case in protocol["cases"] if case["bucket_target_tokens"] == target]
        positions = {index: 0 for index in range(8)}
        placements = {name: 0 for name in ("before", "after", "between")}
        arm_positions = {arm: [0] * len(ARMS) for arm in ARMS}
        for case in bucket:
            positions[case["query_record_index"]] += 1
            placements[case["filler_placement"]] += 1
            if set(case["arm_order"]) != set(ARMS) or len(case["arm_order"]) != len(ARMS):
                raise ValueError("arm order is not a permutation")
            for index, arm in enumerate(case["arm_order"]):
                arm_positions[arm][index] += 1
            if abs(case["token_audit"]["target_prefix_tokens"] - target) > 8:
                raise ValueError("actual target prefix is outside its frozen bucket")
        if set(positions.values()) != {2}:
            raise ValueError("queried record positions are not balanced")
        if max(placements.values()) - min(placements.values()) > 1:
            raise ValueError("filler placements are not balanced")
        if any(max(counts) - min(counts) > 1 for counts in arm_positions.values()):
            raise ValueError("arm execution positions are not block balanced")
    return {
        "schema": "cross-family-length-sweep-token-audit/v1",
        "model_weights_loaded": False,
        "gpu_used": False,
        "cases_sha256": protocol["cases_sha256"],
        "rows": rows,
        "bucket_counts": counts,
    }


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_archived_implementation(protocol: dict[str, Any]) -> ModuleType:
    bindings = {Path(item["path"]).name: resolve(ROOT, item["path"])
                for item in protocol["implementation_files"]}
    load_module("cross_family_alignment", bindings["execution-alignment.py"])
    load_module("cross_family_training", bindings["execution-training.py"])
    load_module("cross_family_transport", bindings["execution-transport.py"])
    return load_module("length_sweep_archived_prefill", bindings["execution-source.py"])


def timed(exp: Any, operation: Callable[[], Any]) -> tuple[Any, float]:
    exp.sync()
    started = time.perf_counter()
    result = operation()
    exp.sync()
    return result, (time.perf_counter() - started) * 1000.0


def eos_ids(model: Any) -> set[int]:
    value = model.generation_config.eos_token_id
    if isinstance(value, int):
        return {value}
    return {int(item) for item in (value or [])}


def run_arm(exp: Any, implementation: ModuleType, case: dict[str, Any], arm: str) -> dict[str, Any]:
    import torch

    if torch.is_grad_enabled():
        raise RuntimeError("length-sweep arms must run with autograd disabled")
    exp.target_forward_lengths.clear()
    exp.sync()
    pipeline_started = time.perf_counter()
    stages: dict[str, float | None] = {
        "tokenize_alignment_ms": None,
        "source_prefill_ms": None,
        "inverse_rope_pool_ms": None,
        "mapping_target_cache_ms": None,
        "native_full_first_forward_ms": None,
        "recipient_first_forward_ms": None,
    }
    source_tokens = 0
    prefix_tokens = len(exp.target_tokenizer.encode(case["prefix"], add_special_tokens=False))
    cache = None
    if arm in {"mapped", "targetzero", "sourcezero", "wrongsource"}:
        text = case["wrong_prefix"] if arm == "wrongsource" else case["prefix"]

        def tokenize() -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
            source = exp.source_tokenizer(
                text, add_special_tokens=False, return_offsets_mapping=True
            )
            target = exp.target_tokenizer(
                text, add_special_tokens=False, return_offsets_mapping=True
            )
            weights = torch.tensor(
                implementation.token_overlap_weights(
                    source["offset_mapping"], target["offset_mapping"],
                    text_length=len(text),
                ),
                device=exp.device,
                dtype=torch.float32,
            )
            suffix = exp.ids(exp.target_tokenizer, case["suffix"])
            return source, target, weights, suffix

        (source_data, target_data, weights, ids), stages["tokenize_alignment_ms"] = timed(
            exp, tokenize
        )
        source_tokens = len(source_data["input_ids"])
        if len(target_data["input_ids"]) != prefix_tokens:
            raise ValueError("runtime target token count differs from frozen audit")
        source_ids = torch.tensor([source_data["input_ids"]], device=exp.device)
        source_output, stages["source_prefill_ms"] = timed(
            exp,
            lambda: exp.source(input_ids=source_ids, use_cache=True, logits_to_keep=1),
        )

        def inverse_and_pool() -> Any:
            content = implementation.content_cache(source_output.past_key_values, exp.source)
            return torch.matmul(weights, content)

        aligned, stages["inverse_rope_pool_ms"] = timed(exp, inverse_and_pool)
        if arm == "sourcezero":
            aligned = torch.zeros_like(aligned)

        def map_cache() -> Any:
            content = exp.mapper(aligned)
            if arm == "targetzero":
                content = torch.zeros_like(content)
            return implementation.cache_from_content(
                content, exp.target, exp.args.normalize_keys
            )

        cache, stages["mapping_target_cache_ms"] = timed(exp, map_cache)
    elif arm == "native":
        ids, stages["tokenize_alignment_ms"] = timed(
            exp,
            lambda: exp.ids(
                exp.target_tokenizer, case["prefix"] + case["suffix"]
            ),
        )
    elif arm == "no_context":
        ids, stages["tokenize_alignment_ms"] = timed(
            exp, lambda: exp.ids(exp.target_tokenizer, case["empty"])
        )
    else:
        raise ValueError(f"unknown arm: {arm}")

    cache_length = None
    if cache is not None:
        cache_length = int(implementation.pairs(cache)[0][0].shape[-2])
        if cache_length != prefix_tokens:
            raise AssertionError("receiver cache length differs from frozen target prefix")
    output, first_forward_ms = timed(
        exp,
        lambda: exp.target(
            input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1
        ),
    )
    if arm == "native":
        stages["native_full_first_forward_ms"] = first_forward_ms
    else:
        stages["recipient_first_forward_ms"] = first_forward_ms
    pipeline_wall_ms = (time.perf_counter() - pipeline_started) * 1000.0
    first_logits = output.logits[:, -1].float()
    if first_logits.requires_grad or not bool(torch.isfinite(first_logits).all()):
        raise FloatingPointError("recipient produced non-finite first logits")
    generated: list[int] = []
    terminated = False
    termination_ids = eos_ids(exp.target)
    generation_started = time.perf_counter()
    for token_index in range(exp.args.max_new_tokens):
        token = output.logits[:, -1].argmax(-1)
        if int(token) in termination_ids:
            terminated = True
            break
        generated.append(int(token))
        if token_index + 1 == exp.args.max_new_tokens:
            break
        output = exp.target(
            input_ids=token[:, None], past_key_values=output.past_key_values,
            use_cache=True, logits_to_keep=1,
        )
        if not bool(torch.isfinite(output.logits).all()):
            raise FloatingPointError("recipient produced non-finite decode logits")
    exp.sync()
    decode_ms = (time.perf_counter() - generation_started) * 1000.0
    answer = exp.target_tokenizer.decode(generated, skip_special_tokens=True).strip()
    if arm in {"mapped", "targetzero", "sourcezero", "wrongsource"}:
        if exp.target_forward_lengths[0] != int(ids.shape[-1]):
            raise AssertionError("translated arm performed target-prefix replay")
    gold = case["wrong_answer"] if arm == "wrongsource" else case["answer"]
    normalized = answer.lower().strip(". !\n")
    stage_sum = sum(value for value in stages.values() if value is not None)
    correct_original = terminated and normalized == case["answer"]
    correct_counterfactual = terminated and normalized == case["wrong_answer"]
    return {
        "case_id": case["id"],
        "pair_id": case["pair_id"],
        "bucket_target_tokens": case["bucket_target_tokens"],
        "arm": arm,
        "arm_order": case["arm_order"],
        "answer": answer,
        "gold": gold,
        "original_gold": case["answer"],
        "correct": correct_counterfactual if arm == "wrongsource" else correct_original,
        "correct_original": correct_original,
        "correct_counterfactual": correct_counterfactual,
        "terminated_with_eos": terminated,
        "generated_tokens": generated,
        "finite_first_logits": True,
        "autograd_enabled": False,
        "source_tokens": source_tokens,
        "target_prefix_tokens": prefix_tokens,
        "target_input_tokens": int(ids.shape[-1]),
        "target_forward_lengths": exp.target_forward_lengths.copy(),
        "cache_seq_length_before_first_forward": cache_length,
        "target_prefix_forwarded": arm == "native",
        "stage_ms": stages,
        "pipeline_to_first_token_ms": pipeline_wall_ms,
        "instrumented_stage_sum_ms": stage_sum,
        "pipeline_latency_comparable": arm in {"native", "mapped"},
        "decode_after_first_forward_ms": decode_ms,
        "first_logits": first_logits.detach().cpu(),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    paired: dict[str, Any] = {}
    for bucket in (90, 256, 512, 1024):
        summary[str(bucket)] = {}
        for arm in ARMS:
            subset = [row for row in rows
                      if row["bucket_target_tokens"] == bucket and row["arm"] == arm]
            stage_names = subset[0]["stage_ms"] if subset else {}
            summary[str(bucket)][arm] = {
                "count": len(subset),
                "correct": sum(row["correct"] for row in subset),
                "accuracy": statistics.mean(row["correct"] for row in subset),
                "eos_termination_rate": statistics.mean(
                    row["terminated_with_eos"] for row in subset
                ),
                "median_stage_ms": {
                    name: (statistics.median(values) if values else None)
                    for name in stage_names
                    for values in [[row["stage_ms"][name] for row in subset
                                    if row["stage_ms"][name] is not None]]
                },
                "median_pipeline_to_first_token_ms": statistics.median(
                    row["pipeline_to_first_token_ms"] for row in subset
                ),
                "pipeline_latency_comparable": arm in {"native", "mapped"},
            }
        by_case = {
            case_id: {row["arm"]: row for row in rows if row["case_id"] == case_id}
            for case_id in {row["case_id"] for row in rows
                            if row["bucket_target_tokens"] == bucket}
        }
        deltas = [
            arms["mapped"]["pipeline_to_first_token_ms"]
            - arms["native"]["pipeline_to_first_token_ms"]
            for arms in by_case.values()
        ]
        ratios = [
            arms["mapped"]["pipeline_to_first_token_ms"]
            / arms["native"]["pipeline_to_first_token_ms"]
            for arms in by_case.values()
        ]
        paired[str(bucket)] = {
            "count": len(deltas),
            "median_mapped_minus_native_ms": statistics.median(deltas),
            "median_mapped_over_native_ratio": statistics.median(ratios),
            "computed_from_per_case_synchronized_pipeline_values": True,
        }
    return {
        "schema": "cross-family-length-sweep-summary/v1",
        "quality_certified": False,
        "scope": "benign filler length generalization for the frozen v8 translator",
        "historic_ttft_comparable": False,
        "buckets": summary,
        "paired_mapped_vs_native": paired,
    }


def experiment_args(protocol: dict[str, Any], output: Path, device: str) -> Any:
    return SimpleNamespace(
        source=protocol["models"]["source"]["path"],
        target=protocol["models"]["target"]["path"],
        output=output,
        device=device,
        attention="eager",
        source_attention="sdpa",
        target_dtype="float16",
        seed=protocol["seed"],
        alignment="overlap",
        normalize_keys=False,
        rank=64,
        max_new_tokens=8,
    )


def freeze_experiment(exp: Any) -> None:
    if exp.mapper is None:
        raise RuntimeError("frozen checkpoint did not initialize the translator")
    exp.source.eval().requires_grad_(False)
    exp.target.eval().requires_grad_(False)
    exp.mapper.eval().requires_grad_(False)


def execute(protocol_path: Path, output: Path, device: str) -> None:
    protocol = json.loads(protocol_path.read_text())
    validate_protocol(protocol)
    source_tokenizer, target_tokenizer = load_tokenizers(protocol)
    token_audit = audit_protocol_cases(protocol, source_tokenizer, target_tokenizer)
    output.mkdir(parents=True, exist_ok=False)
    (output / "token-audit.json").write_text(json.dumps(token_audit, indent=2) + "\n")
    implementation = load_archived_implementation(protocol)
    args = experiment_args(protocol, output, device)
    load_started = time.perf_counter()
    exp = implementation.Experiment(args)
    exp.load(resolve(ROOT, protocol["checkpoint"]["path"]))
    freeze_experiment(exp)
    model_load_seconds = time.perf_counter() - load_started
    config = {
        "schema": "cross-family-length-sweep-run/v1",
        "quality_certified": False,
        "training_performed": False,
        "protocol_sha256": file_sha(protocol_path),
        "checkpoint_sha256": protocol["checkpoint"]["sha256"],
        "run_source_sha256": file_sha(Path(__file__)),
        "device": device,
        "model_load_seconds_excluded_from_latency": model_load_seconds,
        "network_time_excluded": True,
        "disk_load_time_excluded": True,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "execution-run.py").write_bytes(Path(__file__).read_bytes())
    (output / "frozen-protocol.json").write_bytes(protocol_path.read_bytes())
    rows: list[dict[str, Any]] = []
    import torch

    with torch.inference_mode():
        for case in protocol["warmups"]:
            for arm in case["arm_order"]:
                warmup = run_arm(exp, implementation, case, arm)
                del warmup
    (output / "warmup-status.json").write_text(json.dumps({
        "schema": "cross-family-length-sweep-warmup/v1",
        "excluded_from_rows_and_metrics": True,
        "cases": [case["id"] for case in protocol["warmups"]],
    }, indent=2) + "\n")
    with torch.inference_mode():
        for case in protocol["cases"]:
            for arm in case["arm_order"]:
                row = run_arm(exp, implementation, case, arm)
                logits = row.pop("first_logits")
                rows.append(row)
                del logits
                with (output / "length-sweep-rows.jsonl").open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
    (output / "summary.json").write_text(json.dumps(summarize(rows), indent=2) + "\n")
    (output / "DONE.json").write_text(json.dumps({
        "finished_unix": time.time(),
        "quality_certified": False,
        "training_performed": False,
        "rows": len(rows),
    }, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    validate_protocol(protocol)
    source_tokenizer, target_tokenizer = load_tokenizers(protocol)
    audit = audit_protocol_cases(protocol, source_tokenizer, target_tokenizer)
    if args.audit_only:
        print(json.dumps(audit, indent=2))
        return
    if args.output is None:
        parser.error("--output is required unless --audit-only is used")
    execute(args.protocol, args.output, args.device)


if __name__ == "__main__":
    main()
