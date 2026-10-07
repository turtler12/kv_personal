"""Verify full-prompt chat transfer on frozen V4 examples; never train or tune."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import torch
import transformers

from decode import generate_from_output, initial_target_forward
from engine import (
    TransferEngine,
    _chat_prompt_ids,
    _eos_ids,
    _sampling_policy,
    _runtime_devices,
    _select_token,
    _synchronize_all,
    _trace_forward_lengths,
)
from kv_transfer import map_prefix, prefill_prefix, validate_cache


def compare_logits(reference, candidate):
    a, b = reference.float().cpu(), candidate.float().cpu()
    log_a, log_b = a.log_softmax(-1), b.log_softmax(-1)
    return {
        "mae": float((a - b).abs().mean()),
        "max_abs": float((a - b).abs().max()),
        "kl_reference_to_candidate": float((log_a.exp() * (log_a - log_b)).sum()),
        "first_token_agreement": int(a.argmax()) == int(b.argmax()),
        "top_k_overlap": {
            str(k): len(
                set(a.topk(min(k, a.numel())).indices.tolist())
                & set(b.topk(min(k, b.numel())).indices.tolist())
            )
            / min(k, a.numel())
            for k in (5, 10, 50)
        },
    }


def compare_tokens(reference, candidate):
    common = 0
    for a, b in zip(reference, candidate):
        if a != b:
            break
        common += 1
    return {
        "identical": list(reference) == list(candidate),
        "common_prefix_tokens": common,
        "positional_agreement": sum(a == b for a, b in zip(reference, candidate))
        / max(len(reference), len(candidate), 1),
    }


def run_arm(engine, ids, arm, max_tokens, *, teacher_ids=None):
    """The complete measured arm includes cache capture, mapping and placement."""
    source, target = engine._runtimes["qwen3-8b"], engine._runtimes["qwen3-32b"]
    devices = tuple(
        dict.fromkeys((*_runtime_devices(source), *_runtime_devices(target)))
    )

    def clock():
        _synchronize_all(devices)
        return time.perf_counter()

    timings = {}
    prefix = None
    direct_cache = None
    baseline_allocated = {}
    for device in devices:
        if device.type == "cuda":
            baseline_allocated[str(device)] = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
    start = clock()
    first_token_at = None

    def mark_first_token():
        nonlocal first_token_at
        first_token_at = clock()

    with _trace_forward_lengths(target.model) as forwards:
        if arm == "mapped":
            source_pairs = prefill_prefix(source, ids[:-1])
            captured = clock()
            timings["source_prefill_ms"] = (captured - start) * 1000
            prefix = map_prefix(
                engine._mapper("qwen3-8b", "qwen3-32b"), source_pairs, target
            )
            del source_pairs
            mapped = clock()
            timings["mapping_and_placement_ms"] = (mapped - captured) * 1000
        elif arm == "reinjected":
            prefix = prefill_prefix(target, ids[:-1])
            captured = clock()
            timings["native_prefix_prefill_ms"] = (captured - start) * 1000
        elif arm == "split_native":
            direct_cache = initial_target_forward(
                target, ids[:-1], prefix_pairs=None
            ).past_key_values
            captured = clock()
            timings["native_prefix_prefill_ms"] = (captured - start) * 1000
        elif arm != "native":
            raise ValueError(arm)
        preparation_forwards = list(forwards)
        geometry = None
        if prefix is not None:
            validate_cache(prefix, target, expected_length=len(ids) - 1)
            geometry = [
                {
                    "k": list(k.shape),
                    "v": list(v.shape),
                    "dtype": str(k.dtype),
                    "device": str(k.device),
                }
                for k, v in prefix
            ]
        before = clock()
        if direct_cache is None:
            output = initial_target_forward(target, ids, prefix_pairs=prefix)
        else:
            device = target.model.get_input_embeddings().weight.device
            position = len(ids) - 1
            with torch.inference_mode():
                output = target.model(
                    input_ids=torch.tensor(
                        [[ids[-1]]], dtype=torch.long, device=device
                    ),
                    past_key_values=direct_cache,
                    cache_position=torch.tensor([position], device=device),
                    position_ids=torch.tensor([[position]], device=device),
                    attention_mask=torch.ones(
                        (1, len(ids)), dtype=torch.long, device=device
                    ),
                    use_cache=True,
                    logits_to_keep=1,
                )
        boundary = clock()
        timings["target_initial_forward_ms"] = (boundary - before) * 1000
        logits = output.logits[0, -1].detach()
        if teacher_ids is None:
            decoded = generate_from_output(
                target,
                output,
                prompt_length=len(ids),
                max_tokens=max_tokens,
                sampling=_sampling_policy(0, 1, 0, 0),
                select_token=_select_token,
                eos_ids=_eos_ids(target),
                on_first_token=mark_first_token,
            )
            generated = list(decoded.token_ids)
            visible = list(decoded.visible_token_ids)
            finish = decoded.finish_reason
            teacher_logits = []
        else:
            generated, visible, teacher_logits = [], [], [logits]
            cache = output.past_key_values
            device = target.model.get_input_embeddings().weight.device
            for i, token in enumerate(teacher_ids[:-1]):
                pos = len(ids) + i
                with torch.inference_mode():
                    output = target.model(
                        input_ids=torch.tensor([[token]], device=device),
                        past_key_values=cache,
                        cache_position=torch.tensor([pos], device=device),
                        position_ids=torch.tensor([[pos]], device=device),
                        attention_mask=torch.ones(
                            (1, pos + 1), dtype=torch.long, device=device
                        ),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                cache = output.past_key_values
                teacher_logits.append(output.logits[0, -1].detach().float().cpu())
            finish = "teacher_forced"
        end = clock()
    timings["target_decode_ms"] = (end - boundary) * 1000
    timings["internal_first_logits_ms"] = (boundary - start) * 1000
    if first_token_at is not None:
        timings["internal_first_token_ms"] = (first_token_at - start) * 1000
    timings["total_ms"] = (end - start) * 1000
    return {
        "arm": arm,
        "prompt_tokens": len(ids),
        "generation_token_ids": generated,
        "text": target.tokenizer.decode(visible, skip_special_tokens=True),
        "finish_reason": finish,
        "timings": timings,
        "preparation_target_forward_lengths": preparation_forwards,
        "target_forward_lengths": list(forwards),
        "prefix_geometry": geometry,
        "logits": logits.float().cpu(),
        "teacher_logits": [value.float().cpu() for value in teacher_logits],
        "peak_allocated_bytes": {
            str(device): torch.cuda.max_memory_allocated(device)
            for device in set(devices)
            if device.type == "cuda"
        },
        "baseline_allocated_bytes": baseline_allocated,
    }


def serializable(row):
    return {k: v for k, v in row.items() if k not in {"logits", "teacher_logits"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--documents", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--lengths", type=int, nargs="*", default=[2048, 8192])
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a new evidence file")
    if args.documents < 1 or args.repetitions < 1 or not 1 <= args.max_tokens <= 4096:
        parser.error(
            "documents/repetitions must be positive; max-tokens must be 1–4096"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset_bytes = args.dataset.read_bytes()
    documents = json.loads(dataset_bytes)["splits"]["test"][: args.documents]
    engine = TransferEngine()
    engine.prepare_chat()
    tokenizer = engine._runtimes["qwen3-32b"].tokenizer
    mapper = engine._mapper("qwen3-8b", "qwen3-32b")

    def tokens(context, query):
        return _chat_prompt_ids(
            tokenizer, [{"role": "user", "content": context + "\n\n" + query}]
        )

    result = {
        "schema": "onetriangle.chat-verification.v1",
        "started": time.time(),
        "provenance": {
            "mapper_sha256": mapper.digest,
            "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
            "models": engine.models(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
        },
        "rows": [],
        "latency": [],
        "checks": {},
        "scope": "Frozen V4 synthetic examples; changed N-1 chat boundary; no training or model selection.",
    }
    first = documents[0]
    warm_ids = tokens(first["context"], first["questions"][0]["query"])
    for arm in ("native", "split_native", "reinjected", "mapped"):
        run_arm(engine, warm_ids, arm, 2)
    for di, doc in enumerate(documents):
        for qi, question in enumerate(doc["questions"]):
            ids = tokens(doc["context"], question["query"])
            arms = (
                ("native", "split_native", "reinjected", "mapped")
                if (di + qi) % 2 == 0
                else ("mapped", "reinjected", "split_native", "native")
            )
            observed = {arm: run_arm(engine, ids, arm, args.max_tokens) for arm in arms}
            row = {
                "document": doc["id"],
                "question": qi,
                "answer": question["answer"],
                "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                "arms": {arm: serializable(value) for arm, value in observed.items()},
                "logits": {
                    arm: compare_logits(
                        observed["native"]["logits"], observed[arm]["logits"]
                    )
                    for arm in ("reinjected", "mapped")
                },
                "split_native_control": {
                    "logits": compare_logits(
                        observed["split_native"]["logits"],
                        observed["reinjected"]["logits"],
                    ),
                    "tokens": compare_tokens(
                        observed["split_native"]["generation_token_ids"],
                        observed["reinjected"]["generation_token_ids"],
                    ),
                },
                "tokens": {
                    arm: compare_tokens(
                        observed["native"]["generation_token_ids"],
                        observed[arm]["generation_token_ids"],
                    )
                    for arm in ("reinjected", "mapped")
                },
            }
            for arm, value in row["arms"].items():
                value["answer_exact"] = value["text"].strip() == question["answer"]
                value["correct"] = (
                    value["answer_exact"] and value["finish_reason"] == "stop"
                )
            # Reproduce the established context/query interface separately.
            old_source = engine.prefill("qwen3-8b", doc["context"])
            old_target = None
            try:
                old_target = engine.transfer(
                    old_source["id"], "qwen3-32b", mode="mapped"
                )
                row["original_interface"] = engine.decode(
                    old_target["id"], question["query"], max_new_tokens=args.max_tokens
                )
                row["original_interface"]["correct"] = (
                    row["original_interface"]["text"].strip() == question["answer"]
                    and row["original_interface"]["finish_reason"] == "eos"
                )
            finally:
                if old_target:
                    engine.delete(old_target["id"])
                engine.delete(old_source["id"])
            if qi == 0:
                repeat = run_arm(engine, ids, "reinjected", args.max_tokens)
                row["reinjection_repeat_identical"] = (
                    repeat["generation_token_ids"]
                    == observed["reinjected"]["generation_token_ids"]
                )
                repeat = run_arm(engine, ids, "mapped", args.max_tokens)
                row["mapped_repeat_identical"] = (
                    repeat["generation_token_ids"]
                    == observed["mapped"]["generation_token_ids"]
                )
                teacher = tokenizer.encode(
                    question["answer"], add_special_tokens=False
                )[:8]
                a, b = [
                    run_arm(engine, ids, arm, args.max_tokens, teacher_ids=teacher)
                    for arm in ("native", "mapped")
                ]
                row["teacher_forced"] = [
                    compare_logits(x, y)
                    for x, y in zip(a["teacher_logits"], b["teacher_logits"])
                ]
                changed = tokens(doc["control"]["wrong_context"], question["query"])
                row["changed_fact"] = serializable(
                    run_arm(engine, changed, "mapped", args.max_tokens)
                )
                row["changed_fact"]["answer"] = doc["control"][
                    "wrong_context_question0_answer"
                ]
                row["changed_fact"]["correct"] = (
                    row["changed_fact"]["text"].strip() == row["changed_fact"]["answer"]
                    and row["changed_fact"]["finish_reason"] == "stop"
                )
                row["no_context"] = serializable(
                    run_arm(
                        engine, tokens("", question["query"]), "mapped", args.max_tokens
                    )
                )
                row["no_context"]["answered_gold"] = (
                    row["no_context"]["text"].strip() == question["answer"]
                )
            result["rows"].append(row)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        "document": di,
                        "question": qi,
                        "correct": {k: v["correct"] for k, v in row["arms"].items()},
                    }
                ),
                flush=True,
            )
    for length in args.lengths:
        ids = list(warm_ids)
        filler = tokenizer.encode(
            " Routine checks completed without changes to the service records.",
            add_special_tokens=False,
        )
        if len(ids) < length:
            # Insert neutral filler before the question by constructing a fresh complete chat.
            context = (
                first["context"]
                + "\n"
                + tokenizer.decode(
                    (filler * (length // len(filler) + 1))[: length - len(ids)],
                    skip_special_tokens=False,
                )
            )
            ids = tokens(context, first["questions"][0]["query"])
        for arm in ("native", "mapped"):
            run_arm(engine, ids, arm, 2)
        for repeat in range(args.repetitions):
            arms = ("native", "mapped") if repeat % 2 == 0 else ("mapped", "native")
            result["latency"].append(
                {
                    "requested_length": length,
                    "actual_tokens": len(ids),
                    "repeat": repeat,
                    "arms": {
                        arm: serializable(run_arm(engine, ids, arm, 8)) for arm in arms
                    },
                }
            )
    result["checks"] = {
        "mapped_zero_target_preparation": all(
            not r["arms"]["mapped"]["preparation_target_forward_lengths"]
            for r in result["rows"]
        ),
        "mapped_target_calls_one_token": all(
            set(r["arms"]["mapped"]["target_forward_lengths"]) == {1}
            for r in result["rows"]
        ),
        "reinjection_repeat_identical": all(
            r.get("reinjection_repeat_identical", True) for r in result["rows"]
        ),
        "mapped_repeat_identical": all(
            r.get("mapped_repeat_identical", True) for r in result["rows"]
        ),
        "native_cache_roundtrip_logits": all(
            r["split_native_control"]["logits"]["max_abs"] <= 1e-5
            for r in result["rows"]
        ),
        "native_cache_roundtrip_tokens": all(
            r["split_native_control"]["tokens"]["identical"] for r in result["rows"]
        ),
        "no_retained_sessions": engine.health()["sessions"] == 0,
    }
    result["summary"] = {
        "questions": len(result["rows"]),
        "correct": {
            arm: sum(r["arms"][arm]["correct"] for r in result["rows"])
            for arm in ("native", "reinjected", "mapped")
        },
        "original_interface_correct": sum(
            r["original_interface"]["correct"] for r in result["rows"]
        ),
        "native_reinjected_identical": sum(
            r["tokens"]["reinjected"]["identical"] for r in result["rows"]
        ),
        "latency": {
            str(length): {
                arm: statistics.median(
                    r["arms"][arm]["timings"]["internal_first_logits_ms"]
                    for r in result["latency"]
                    if r["requested_length"] == length
                )
                for arm in ("native", "mapped")
            }
            for length in args.lengths
        },
    }
    result["completed"] = time.time()
    result["passed_mechanics"] = all(result["checks"].values())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {"checks": result["checks"], "summary": result["summary"]}, indent=2
        ),
        flush=True,
    )
    if not result["passed_mechanics"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
