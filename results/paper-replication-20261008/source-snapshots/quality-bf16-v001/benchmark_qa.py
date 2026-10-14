"""Bounded Qasper/HotpotQA quality benchmark for a folded HeteroFold map.

This is a two-task quality lane, not a claim to reproduce every benchmark in
HeteroFold.  ``prepare`` freezes the 200 official THUDM/LongBench test rows for
Qasper and HotpotQA at one resolved dataset revision.  ``run`` performs paired
generations for native receiver prefill, mapped-cache transfer, and a
no-context control, then reports official LongBench token F1 and paired
bootstrap intervals.  The default decoding follows HeteroFold Appendix A.1.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import string
import sys
import time
import traceback
from typing import Any, Iterable, Mapping, Sequence
from zipfile import ZipFile


DATASET_REPO = "THUDM/LongBench"
DATASETS = ("qasper", "hotpotqa")
EXPECTED_PER_DATASET = 200
DEFAULT_BOOTSTRAP_SAMPLES = 10_000
DEFAULT_SEED = 17
DEFAULT_GENERATION_SEED = 20260929
PAPER_DECODING = {
    "name": "paper-sampling",
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
}
PROMPTS = {
    "qasper": (
        "You are given a scientific article and a question. Answer the question as "
        "concisely as you can, using a single phrase or sentence if possible. If the "
        "question cannot be answered based on the information in the article, write "
        '"unanswerable". If the question is a yes/no question, answer "yes", "no", or '
        '"unanswerable". Do not provide any explanation.\n\nArticle: {context}\n\n '
        "Answer the question based on the above article as concisely as you can, using "
        "a single phrase or sentence if possible. If the question cannot be answered "
        'based on the information in the article, write "unanswerable". If the question '
        'is a yes/no question, answer "yes", "no", or "unanswerable". Do not provide '
        "any explanation.\n\nQuestion: {input}\n\nAnswer:"
    ),
    "hotpotqa": (
        "Answer the question based on the given passages. Only give me the answer and "
        "do not output any other words.\n\nThe following are given passages.\n"
        "{context}\n\nAnswer the question based on the given passages. Only give me the "
        "answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"
    ),
}
MAX_NEW_TOKENS = {"qasper": 128, "hotpotqa": 32}
ARMS = ("native", "mapped", "no_context")
MAP_RUNTIMES = ("cpu-fp32", "receiver-bf16")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def stable_hash(*parts: Any) -> str:
    return sha256_bytes("\0".join(str(part) for part in parts).encode())


def file_metadata(path: Path) -> dict[str, Any]:
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            size += len(chunk)
            digest.update(chunk)
    return {"path": str(path), "bytes": size, "sha256": digest.hexdigest()}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: row is not an object")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(canonical_json(row) + "\n" for row in rows))


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def recover_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read durable rows, repairing only an incomplete final write."""
    rows: list[dict[str, Any]] = []
    with path.open("r+b") as handle:
        while True:
            start = handle.tell()
            raw = handle.readline()
            if not raw:
                break
            terminated = raw.endswith(b"\n")
            try:
                row = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if terminated:
                    raise ValueError(f"{path}: malformed durable JSONL row") from None
                handle.seek(start)
                handle.truncate()
                handle.flush()
                os.fsync(handle.fileno())
                break
            if not isinstance(row, dict):
                raise ValueError(f"{path}: generation row is not an object")
            rows.append(row)
            if not terminated:
                handle.seek(0, os.SEEK_END)
                handle.write(b"\n")
                handle.flush()
                os.fsync(handle.fileno())
    return rows


def append_jsonl_durable(handle: Any, row: Mapping[str, Any]) -> None:
    handle.write(canonical_json(row) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def validate_resume_identity(metadata_path: Path, identity: Mapping[str, Any]) -> None:
    if not metadata_path.exists() or json.loads(metadata_path.read_text()).get(
        "identity"
    ) != identity:
        raise ValueError("resume identity differs from existing benchmark output")


def validate_resume_rows(
    rows: Sequence[Mapping[str, Any]], expected_case_hashes: Mapping[str, str]
) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    for source_row in rows:
        row = dict(source_row)
        row_id = str(row.get("id"))
        if row_id in completed:
            raise ValueError(f"duplicate resumed generation ID: {row_id}")
        if expected_case_hashes.get(row_id) != row.get("case_sha256"):
            raise ValueError("resumed generation row differs from frozen case")
        completed[row_id] = row
    return completed


def split_prompt(dataset: str, context: str, question: str) -> tuple[str, str]:
    """Split the official prompt at the transferred-context boundary."""
    template = PROMPTS[dataset]
    marker = "{context}"
    before, after = template.split(marker, 1)
    shared_text = before + context
    native_suffix = after.format(input=question)
    if shared_text + native_suffix != template.format(context=context, input=question):
        raise AssertionError("LongBench prompt partition changed")
    return shared_text, native_suffix


def _source_id(row: Mapping[str, Any], dataset: str) -> tuple[str, bool]:
    value = row.get("_id") or row.get("id")
    if isinstance(value, (str, int)) and str(value):
        return str(value), False
    public = {key: row.get(key) for key in ("input", "context", "answers")}
    return "sha256:" + stable_hash(dataset, canonical_json(public)), True


def prepare_cases(
    streams: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    resolved_revision: str,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    target = EXPECTED_PER_DATASET if limit is None else min(limit, EXPECTED_PER_DATASET)
    cases, deviations = [], Counter()
    for dataset in DATASETS:
        seen_ids, seen_content = set(), set()
        selected = []
        for row in streams[dataset]:
            question, context, answers = row.get("input"), row.get("context"), row.get("answers")
            if not isinstance(question, str) or not isinstance(context, str):
                deviations[f"{dataset}.invalid_text"] += 1
                continue
            if not isinstance(answers, (list, tuple)) or not answers or not all(
                isinstance(answer, str) and answer for answer in answers
            ):
                deviations[f"{dataset}.invalid_answers"] += 1
                continue
            source_id, synthesized = _source_id(row, dataset)
            if synthesized:
                deviations[f"{dataset}.missing_id_used_hash"] += 1
            content_hash = sha256_bytes(
                canonical_json({"context": context, "question": question}).encode()
            )
            if source_id in seen_ids:
                deviations[f"{dataset}.duplicate_id"] += 1
                continue
            if content_hash in seen_content:
                deviations[f"{dataset}.duplicate_content"] += 1
                continue
            seen_ids.add(source_id)
            seen_content.add(content_hash)
            shared_text, suffix = split_prompt(dataset, context, question)
            case_id = stable_hash("longbench-case", resolved_revision, dataset, source_id)
            selected.append(
                {
                    "id": case_id,
                    "dataset": dataset,
                    "source_id": source_id,
                    "source_revision": resolved_revision,
                    "shared_text": shared_text,
                    "question_suffix": suffix,
                    "answers": list(answers),
                    "official_length": row.get("length"),
                    "max_new_tokens": MAX_NEW_TOKENS[dataset],
                    "content_sha256": content_hash,
                    "case_sha256": stable_hash(
                        case_id, dataset, shared_text, suffix, canonical_json(answers)
                    ),
                }
            )
            if len(selected) == target:
                break
        if len(selected) != target:
            raise ValueError(f"{dataset}: requested {target} official rows, found {len(selected)}")
        cases.extend(selected)
    if len({case["id"] for case in cases}) != len(cases):
        raise AssertionError("benchmark case IDs overlap")
    return cases, {
        "scope": "smoke" if limit is not None else "full-qasper-hotpotqa",
        "limit_per_dataset": limit,
        "counts": dict(sorted(Counter(case["dataset"] for case in cases).items())),
        "sampling_deviations": dict(sorted(deviations.items())),
    }


def normalize_answer(value: str) -> str:
    """Official LongBench/SQuAD English QA normalization."""
    lowered = value.lower()
    unpunctuated = "".join(character for character in lowered if character not in set(string.punctuation))
    article_free = re.sub(r"\b(a|an|the)\b", " ", unpunctuated)
    return " ".join(article_free.split())


def token_f1(prediction: str, reference: str) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    reference_tokens = normalize_answer(reference).split()
    common = Counter(prediction_tokens) & Counter(reference_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(prediction_tokens)
    recall = same / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def max_reference_f1(prediction: str, references: Sequence[str]) -> float:
    if not references:
        raise ValueError("references must be nonempty")
    return max(token_f1(prediction, reference) for reference in references)


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires values")
    position = probability * (len(ordered) - 1)
    lower, upper = int(position), min(int(position) + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def paired_bootstrap_ci(
    left: Sequence[float],
    right: Sequence[float],
    *,
    samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> list[float] | None:
    if len(left) != len(right) or not left:
        raise ValueError("paired bootstrap requires equally sized nonempty inputs")
    if samples == 0:
        return None
    if samples < 0:
        raise ValueError("bootstrap samples must be nonnegative")
    differences = [a - b for a, b in zip(left, right, strict=True)]
    rng, count = random.Random(seed), len(differences)
    estimates = [
        100 * sum(differences[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(samples)
    ]
    return [_percentile(estimates, 0.025), _percentile(estimates, 0.975)]


def score_generations(
    rows: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if not rows:
        raise ValueError("no generations to score")
    identifiers = [str(row["id"]) for row in rows]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("duplicate generation IDs")
    scored = []
    for row in rows:
        references = row.get("answers")
        outputs = row.get("outputs")
        if not isinstance(references, list) or not isinstance(outputs, dict):
            raise ValueError("generation row lacks answers or outputs")
        arm_scores = {
            arm: max_reference_f1(str(outputs[arm]), references) for arm in ARMS
        }
        scored.append({"id": row["id"], "dataset": row["dataset"], **arm_scores})

    def aggregate(subset: Sequence[Mapping[str, Any]], seed_offset: int) -> dict[str, Any]:
        arm_values = {arm: [float(row[arm]) for row in subset] for arm in ARMS}
        return {
            "count": len(subset),
            "f1": {
                arm: 100 * sum(values) / len(values) for arm, values in arm_values.items()
            },
            "paired_delta_f1": {
                "mapped_minus_native": 100
                * sum(a - b for a, b in zip(arm_values["mapped"], arm_values["native"], strict=True))
                / len(subset),
                "mapped_minus_no_context": 100
                * sum(a - b for a, b in zip(arm_values["mapped"], arm_values["no_context"], strict=True))
                / len(subset),
            },
            "paired_bootstrap_95_ci": {
                "mapped_minus_native": paired_bootstrap_ci(
                    arm_values["mapped"], arm_values["native"],
                    samples=bootstrap_samples, seed=bootstrap_seed + seed_offset,
                ),
                "mapped_minus_no_context": paired_bootstrap_ci(
                    arm_values["mapped"], arm_values["no_context"],
                    samples=bootstrap_samples, seed=bootstrap_seed + seed_offset + 1,
                ),
            },
        }

    return {
        "metric": "official LongBench English QA token F1; max over references; percent scale",
        "overall": aggregate(scored, 0),
        "by_dataset": {
            dataset: aggregate([row for row in scored if row["dataset"] == dataset], index * 10)
            for index, dataset in enumerate(DATASETS, 1)
        },
        "bootstrap": {"samples": bootstrap_samples, "seed": bootstrap_seed, "paired": True},
    }


def _load_core() -> Any:
    name = "paper_replication_heterofold_core"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).with_name("heterofold.py")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load HeteroFold helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _decode(tokenizer: Any, ids: Sequence[int]) -> str:
    try:
        return str(tokenizer.decode(ids, skip_special_tokens=True))
    except TypeError:
        return str(tokenizer.decode(ids))


def _tokenize_case(case: Mapping[str, Any], sender_tokenizer: Any,
                   receiver_tokenizer: Any, framing: Any, core: Any) -> dict[str, Any]:
    sender_ids, sender_offsets = core.encode_with_offsets(sender_tokenizer, case["shared_text"])
    receiver_ids, receiver_offsets = core.encode_with_offsets(receiver_tokenizer, case["shared_text"])
    suffix_ids, _ = core.encode_with_offsets(receiver_tokenizer, case["question_suffix"])
    if not sender_ids or not receiver_ids or not suffix_ids:
        raise ValueError(f"case {case['id']} has an empty token partition")
    return {
        "sender_ids": sender_ids,
        "receiver_ids": receiver_ids,
        "suffix_ids": suffix_ids + list(framing.back),
        "front_ids": list(framing.front),
        "alignment": core.shared_boundary_alignment(sender_offsets, receiver_offsets),
    }


def prefill_contract(tokenized: Mapping[str, Sequence[int]]) -> dict[str, dict[str, int]]:
    return {
        "native": {
            "receiver_front_tokens": len(tokenized["front_ids"]),
            "receiver_context_prefill_tokens": len(tokenized["receiver_ids"]),
        },
        "mapped": {
            "receiver_front_tokens": len(tokenized["front_ids"]),
            "receiver_context_prefill_tokens": 0,
        },
        "no_context": {
            "receiver_front_tokens": len(tokenized["front_ids"]),
            "receiver_context_prefill_tokens": 0,
        },
    }


def _load_models(args: argparse.Namespace, core: Any) -> tuple[Any, Any, Any, Any]:
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        MistralCommonBackend,
    )
    import torch

    sender_tokenizer = AutoTokenizer.from_pretrained(args.sender_model, local_files_only=True)
    receiver_tokenizer = MistralCommonBackend.from_pretrained(
        args.receiver_model, local_files_only=True
    )
    sender_outer = AutoModelForCausalLM.from_pretrained(
        args.sender_model, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": args.sender_device}, low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    receiver_outer = AutoModelForImageTextToText.from_pretrained(
        args.receiver_model, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": args.receiver_device}, low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    return (
        core.FrozenDecoder(sender_outer), core.FrozenDecoder(receiver_outer),
        sender_tokenizer, receiver_tokenizer,
    )


def _model_identity(path: str, frozen: Any) -> dict[str, Any]:
    """Match the model identity embedded by heterofold._run_identity."""
    root = Path(path).resolve()
    weight_metadata = []
    if root.is_dir():
        for weight in sorted(root.rglob("*.safetensors")):
            stat = weight.stat()
            weight_metadata.append(
                {
                    "path": str(weight.relative_to(root)),
                    "bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            )
    return {
        "resolved_path": str(root),
        "name_or_path": getattr(frozen.outer.config, "_name_or_path", None),
        "commit_hash": getattr(frozen.outer.config, "_commit_hash", None),
        "model_type": getattr(frozen.outer.config, "model_type", None),
        "layers": len(frozen.layers),
        "kv_width": frozen.kv_width,
        "weight_files": weight_metadata,
    }


def validate_folded_identity(
    folded: Mapping[str, Any], sender_model: str, receiver_model: str,
    sender: Any, receiver: Any, framing: Any,
) -> None:
    identity = folded.get("identity")
    if not isinstance(identity, Mapping):
        raise ValueError("folded map lacks its training run identity")
    current_sender = _model_identity(sender_model, sender)
    current_receiver = _model_identity(receiver_model, receiver)
    if identity.get("sender") != current_sender:
        raise ValueError("folded map sender identity differs from loaded weights")
    if identity.get("receiver") != current_receiver:
        raise ValueError("folded map receiver identity differs from loaded weights")
    training_protocol = identity.get("protocol")
    expected_framing = {"front": list(framing.front), "back": list(framing.back)}
    if not isinstance(training_protocol, Mapping) or any(
        list(training_protocol.get(key, ())) != value
        for key, value in expected_framing.items()
    ):
        raise ValueError("folded map receiver framing differs from current tokenizer")
    if bool(training_protocol.get("plain_text", False)):
        raise ValueError("folded map used plain-text framing but benchmark uses native chat framing")


def decoding_protocol(name: str, seed: int) -> dict[str, Any]:
    if seed < 0:
        raise ValueError("generation seed must be nonnegative")
    if name == "paper-sampling":
        settings = dict(PAPER_DECODING)
    elif name == "greedy":
        settings = {"name": "greedy"}
    else:
        raise ValueError(f"unsupported decoding protocol: {name}")
    return {
        **settings,
        "seed": seed,
        "seed_status": "local explicit seed; paper does not publish a sampling seed",
        "arm_coupling": (
            "common random numbers: native, mapped, and no_context each use a fresh "
            "generator initialized to the same deterministic per-case seed"
        ),
        "case_seed_scheme": "uint63(sha256('heterofold-longbench-generation\\0' + seed + case_id))",
        "paper_reference": "arXiv:2609.32259v2 Appendix A.1",
    }


def _case_seed(case_id: str, seed: int) -> int:
    return int(stable_hash("heterofold-longbench-generation", seed, case_id)[:16], 16) % (
        2**63 - 1
    )


def _empty_capture(decoder: Any) -> dict[str, list[Any]]:
    import torch

    return {
        kind: [torch.empty((0, decoder.kv_width), dtype=torch.float32) for _ in decoder.layers]
        for kind in ("k", "v")
    }


def _join_raw(left: Mapping[str, Sequence[Any]], right: Mapping[str, Sequence[Any]]) -> dict[str, list[Any]]:
    import torch

    def concatenate(a: Any, b: Any) -> Any:
        if a.device != b.device:
            a = a.to(device=b.device, dtype=b.dtype)
        return torch.cat((a, b), dim=0)

    return {
        kind: [concatenate(a, b) for a, b in zip(left[kind], right[kind], strict=True)]
        for kind in ("k", "v")
    }


def _map_capture(source: Mapping[str, Sequence[Any]], alignment: Sequence[int],
                 folded: Mapping[str, Any], core: Any,
                 runtime_mapper: Any | None = None) -> dict[str, list[Any]]:
    import torch

    if runtime_mapper is not None:
        batched = {
            kind: [tensor.unsqueeze(0) for tensor in source[kind]]
            for kind in ("k", "v")
        }
        batched_alignment = torch.as_tensor(alignment, dtype=torch.long).unsqueeze(0)
        return {
            kind: [
                runtime_mapper.map_layer(batched, batched_alignment, layer, kind).squeeze(0)
                for layer in range(len(runtime_mapper.neighbors))
            ]
            for kind in ("k", "v")
        }

    index = torch.as_tensor(alignment, dtype=torch.long)
    result: dict[str, list[Any]] = {"k": [], "v": []}
    neighbors = folded["neighbors"]
    for layer, source_layers in enumerate(neighbors):
        for kind in ("k", "v"):
            features = torch.cat(
                [source[kind][sender_layer].index_select(0, index) for sender_layer in source_layers],
                dim=-1,
            )
            result[kind].append(core.apply_folded_map(folded["maps"][kind][layer], features).to(torch.bfloat16))
    return result


def _checkpoint_map_metadata(folded: Mapping[str, Any]) -> dict[str, Any]:
    tensors = [
        entry[name]
        for kind in ("k", "v")
        for entry in folded["maps"][kind]
        for name in ("rms", "affine", "bias")
    ]
    return {
        "checkpoint_dtypes": sorted({str(tensor.dtype) for tensor in tensors}),
        "checkpoint_parameter_bytes": sum(
            tensor.numel() * tensor.element_size() for tensor in tensors
        ),
    }


def _load_folded_batch_mapper() -> Any:
    name = "paper_replication_benchmark_latency_for_quality"
    if name in sys.modules:
        return sys.modules[name].FoldedBatchMapper
    path = Path(__file__).with_name("benchmark_latency.py")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load folded BF16 mapper from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.FoldedBatchMapper


def prepare_map_runtime(
    choice: str, folded: Mapping[str, Any], receiver_device: str
) -> tuple[Any | None, dict[str, Any]]:
    """Prepare one explicit quality mapper runtime and its resume identity."""
    import torch

    checkpoint = _checkpoint_map_metadata(folded)
    if choice == "cpu-fp32":
        return None, {
            "name": choice,
            **checkpoint,
            "runtime_map_device": "cpu",
            "runtime_map_dtype": "torch.float32",
            "runtime_parameter_bytes": checkpoint["checkpoint_parameter_bytes"],
            "checkpoint_cast_at_load": False,
            "mapped_output_dtype": "torch.bfloat16",
            "attention_backend": "sdpa",
            "paper_runtime_requires_bfloat16": True,
        }
    if choice == "receiver-bf16":
        device = torch.device(receiver_device)
        mapper = _load_folded_batch_mapper()(folded, device, torch.bfloat16)
        return mapper, {
            "name": choice,
            **mapper.storage_metadata(),
            "runtime_map_device": str(device),
            "mapped_output_dtype": "torch.bfloat16",
            "attention_backend": "sdpa",
        }
    raise ValueError(f"unsupported map runtime: {choice}")


def _sample_token(logits: Any, protocol: Mapping[str, Any], generator: Any) -> int:
    import torch

    if protocol["name"] == "greedy":
        return int(logits.argmax())
    scores = logits.float() / float(protocol["temperature"])
    top_k = min(int(protocol["top_k"]), scores.numel())
    values, indices = torch.topk(scores, top_k)
    probabilities = torch.softmax(values, dim=-1)
    ordered_probabilities, order = torch.sort(probabilities, descending=True)
    cumulative = torch.cumsum(ordered_probabilities, dim=-1)
    remove = cumulative - ordered_probabilities > float(protocol["top_p"])
    ordered_probabilities = ordered_probabilities.masked_fill(remove, 0)
    ordered_probabilities = ordered_probabilities / ordered_probabilities.sum()
    sampled = torch.multinomial(ordered_probabilities, 1, generator=generator)
    return int(indices[order[sampled]].item())


def _generate(receiver: Any, tokenizer: Any, logits: Any, cache: Any,
              max_new_tokens: int, protocol: Mapping[str, Any], seed: int) -> tuple[str, int]:
    import torch

    configured = receiver.outer.generation_config.eos_token_id
    eos = {int(configured)} if isinstance(configured, int) else set(map(int, configured or []))
    generator = torch.Generator(device=logits.device)
    generator.manual_seed(seed)
    generated = []
    for _ in range(max_new_tokens):
        token = _sample_token(logits[0, -1], protocol, generator)
        generated.append(token)
        if token in eos:
            break
        logits, cache = receiver.forward([token], cache)
    return _decode(tokenizer, generated), len(generated)


def _generate_case(case: Mapping[str, Any], folded: Mapping[str, Any], sender: Any,
                   receiver: Any, sender_tokenizer: Any, receiver_tokenizer: Any,
                   framing: Any, core: Any,
                   protocol: Mapping[str, Any] | None = None,
                   runtime_mapper: Any | None = None) -> dict[str, Any]:
    protocol = dict(protocol or decoding_protocol("greedy", DEFAULT_GENERATION_SEED))
    tokenized = _tokenize_case(case, sender_tokenizer, receiver_tokenizer, framing, core)
    contract = prefill_contract(tokenized)
    if contract["mapped"]["receiver_context_prefill_tokens"] != 0:
        raise AssertionError("mapped arm attempted receiver context prefill")

    source = sender.capture(tokenized["sender_ids"])
    mapped = _map_capture(
        source, tokenized["alignment"], folded, core, runtime_mapper
    )
    native_front = (
        receiver.capture(tokenized["front_ids"])
        if tokenized["front_ids"] else _empty_capture(receiver)
    )
    mapped_cache = receiver.native_cache(_join_raw(native_front, mapped))
    mapped_logits, mapped_cache = receiver.forward(tokenized["suffix_ids"], mapped_cache)

    native_ids = tokenized["front_ids"] + tokenized["receiver_ids"] + tokenized["suffix_ids"]
    native_logits, native_cache = receiver.forward(native_ids)
    no_context_ids = tokenized["front_ids"] + tokenized["suffix_ids"]
    no_context_logits, no_context_cache = receiver.forward(no_context_ids)

    outputs, generated_tokens = {}, {}
    case_seed = _case_seed(str(case["id"]), int(protocol["seed"]))
    for arm, logits, cache in (
        ("native", native_logits, native_cache),
        ("mapped", mapped_logits, mapped_cache),
        ("no_context", no_context_logits, no_context_cache),
    ):
        outputs[arm], generated_tokens[arm] = _generate(
            receiver, receiver_tokenizer, logits, cache, int(case["max_new_tokens"]),
            protocol, case_seed,
        )
    return {
        "id": case["id"],
        "dataset": case["dataset"],
        "case_sha256": case["case_sha256"],
        "answers": case["answers"],
        "outputs": outputs,
        "scores": {
            arm: max_reference_f1(outputs[arm], case["answers"]) for arm in ARMS
        },
        "generated_tokens": generated_tokens,
        "generation_seed": case_seed,
        "token_counts": {
            "sender_context": len(tokenized["sender_ids"]),
            "receiver_context": len(tokenized["receiver_ids"]),
            "receiver_suffix": len(tokenized["suffix_ids"]),
        },
        "prefill_contract": contract,
    }


def read_official_archive(path: Path) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Read only the official task members without running the old dataset script."""
    streams, members = {}, []
    with ZipFile(path) as archive:
        for dataset in DATASETS:
            name = f"data/{dataset}.jsonl"
            payload = archive.read(name)
            rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
            if not all(isinstance(row, dict) for row in rows):
                raise ValueError(f"LongBench member {name} contains a non-object row")
            streams[dataset] = rows
            members.append({"path": name, "bytes": len(payload),
                            "sha256": sha256_bytes(payload), "rows": len(rows)})
    return streams, members


def _prepare(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    if args.output.exists() or args.manifest.exists():
        raise ValueError("refusing to overwrite prepared cases or manifest")
    api = HfApi()
    info = api.dataset_info(DATASET_REPO, revision=args.revision, files_metadata=True)
    resolved_revision = str(info.sha)
    source_files = []
    for sibling in info.siblings or []:
        if sibling.rfilename != "data.zip":
            continue
        lfs = getattr(sibling, "lfs", None)
        lfs_sha256 = (
            lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        )
        source_files.append(
            {
                "path": sibling.rfilename,
                "blob_id": getattr(sibling, "blob_id", None),
                "size": getattr(sibling, "size", None),
                "lfs_sha256": lfs_sha256,
            }
        )
    if not source_files:
        raise ValueError("resolved LongBench revision exposes no official data.zip")
    archive_path = Path(hf_hub_download(
        DATASET_REPO, "data.zip", repo_type="dataset", revision=resolved_revision,
        cache_dir=args.cache_dir,
    ))
    archive_metadata = file_metadata(archive_path)
    expected_archive = source_files[0]
    if (expected_archive["lfs_sha256"]
            and archive_metadata["sha256"] != expected_archive["lfs_sha256"]):
        raise ValueError("LongBench archive differs from pinned source hash")
    streams, archive_members = read_official_archive(archive_path)
    cases, audit = prepare_cases(
        streams, resolved_revision=resolved_revision, limit=args.limit
    )
    write_jsonl(args.output, cases)
    artifact = file_metadata(args.output)
    manifest = {
        "schema": "heterofold-longbench-qa-cases.v1",
        "source": {
            "repo": DATASET_REPO,
            "requested_revision": args.revision,
            "resolved_revision": resolved_revision,
            "split": "test",
            "configs": list(DATASETS),
            "files": source_files,
            "downloaded_archive": archive_metadata,
            "archive_members": archive_members,
        },
        "artifact": {
            **artifact,
            "row_ids_sha256": sha256_bytes(
                canonical_json([case["id"] for case in cases]).encode()
            ),
        },
        "protocol": {
            "paper": "arXiv:2609.32259v2",
            "longbench_prompt_source": "THUDM/LongBench config/dataset2prompt.json",
            "longbench_max_generation_source": "THUDM/LongBench config/dataset2maxlen.json",
            "metric": "official English QA token F1, max over references",
            "decoding": {
                **PAPER_DECODING,
                "seed_status": "paper does not publish a sampling seed; run seed is explicit",
            },
            "prompt_sha256": {
                dataset: sha256_bytes(PROMPTS[dataset].encode()) for dataset in DATASETS
            },
            "max_new_tokens": MAX_NEW_TOKENS,
            "references": {
                "heterofold": "https://arxiv.org/abs/2609.32259v2",
                "longbench_prompts": "https://github.com/THUDM/LongBench/blob/main/LongBench/config/dataset2prompt.json",
                "longbench_token_caps": "https://github.com/THUDM/LongBench/blob/main/LongBench/config/dataset2maxlen.json",
                "longbench_metric": "https://github.com/THUDM/LongBench/blob/main/LongBench/metrics.py",
            },
        },
        "deviations": [
            "This lane covers two of the paper's nine benchmark suites (Qasper and HotpotQA); it is not a full nine-benchmark replication.",
            "The public paper does not publish exact selected row IDs; official LongBench test order is frozen here.",
        ],
        "helper_compatibility": {
            "existing_qa_helper": "heterofold._qa_and_latency requires a live HeteroFoldMapper and one global generation cap",
            "benchmark_resolution": "load heterofold-folded-v1 directly and apply official per-task generation caps",
            "reused_primitives": [
                "FrozenDecoder", "ChatFraming", "encode_with_offsets",
                "shared_boundary_alignment", "apply_folded_map",
            ],
        },
        **audit,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _run(args: argparse.Namespace) -> None:
    import torch
    import transformers

    cases_manifest = json.loads(args.manifest.read_text())
    observed_cases = file_metadata(args.cases)
    expected_cases = cases_manifest["artifact"]
    if any(observed_cases[key] != expected_cases[key] for key in ("bytes", "sha256")):
        raise ValueError("prepared LongBench cases differ from manifest")
    cases = read_jsonl(args.cases)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        cases = [
            case for dataset in DATASETS
            for case in [row for row in cases if row["dataset"] == dataset][: args.limit]
        ]
    expected_case_hashes = {case["id"]: case["case_sha256"] for case in cases}
    folded_metadata = file_metadata(args.folded_map)
    folded = torch.load(args.folded_map, map_location="cpu", weights_only=False)
    if folded.get("format") != "heterofold-folded-v1":
        raise ValueError("folded map format is not heterofold-folded-v1")

    core = _load_core()
    sender, receiver, sender_tokenizer, receiver_tokenizer = _load_models(args, core)
    framing = core.ChatFraming.build(receiver_tokenizer)
    validate_folded_identity(
        folded, args.sender_model, args.receiver_model, sender, receiver, framing
    )
    geometry = folded.get("geometry", {})
    expected_geometry = {
        "source_layers": len(sender.layers),
        "receiver_layers": len(receiver.layers),
        "source_width": sender.kv_width,
        "receiver_width": receiver.kv_width,
    }
    if any(int(geometry.get(key, -1)) != value for key, value in expected_geometry.items()):
        raise ValueError("folded map geometry differs from loaded models")

    metadata_path = args.output.with_suffix(args.output.suffix + ".metadata.json")
    failure_path = args.output.with_suffix(args.output.suffix + ".failure.json")
    generation_protocol = decoding_protocol(args.decoding, args.generation_seed)
    protocol_sha256 = sha256_bytes(canonical_json(generation_protocol).encode())
    runtime_mapper, map_runtime = prepare_map_runtime(
        args.map_runtime, folded, args.receiver_device
    )
    identity = {
        "cases_sha256": observed_cases["sha256"],
        "selected_case_ids_sha256": sha256_bytes(
            canonical_json([case["id"] for case in cases]).encode()
        ),
        "folded_map_sha256": folded_metadata["sha256"],
        "benchmark_code_sha256": file_metadata(Path(__file__).resolve())["sha256"],
        "sender_model": str(Path(args.sender_model).resolve()),
        "receiver_model": str(Path(args.receiver_model).resolve()),
        "framing": {"front": list(framing.front), "back": list(framing.back)},
        "decoding_protocol": generation_protocol,
        "decoding_protocol_sha256": protocol_sha256,
        "map_runtime": map_runtime,
        "runtime": {
            "python": sys.version,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "scope": "smoke" if args.limit is not None else cases_manifest["scope"],
    }
    completed: dict[str, dict[str, Any]] = {}
    if args.output.exists():
        if not args.resume:
            raise ValueError(f"refusing to overwrite {args.output}")
        validate_resume_identity(metadata_path, identity)
        completed = validate_resume_rows(recover_jsonl(args.output), expected_case_hashes)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _atomic_json(
            metadata_path,
            {
                "schema": "heterofold-longbench-run.v2",
                "identity": identity,
                "deviations": (
                    ["Greedy decoding deviates from Appendix A.1 paper sampling."]
                    if generation_protocol["name"] == "greedy"
                    else []
                ),
                "unknowns": [
                    "Appendix A.1 does not publish the random seed or sampling RNG implementation."
                ],
            },
        )

    with args.output.open("a", encoding="utf-8") as handle:
        for index, case in enumerate(cases, 1):
            if case["id"] in completed:
                continue
            started = time.perf_counter()
            try:
                row = _generate_case(
                    case, folded, sender, receiver, sender_tokenizer,
                    receiver_tokenizer, framing, core, generation_protocol,
                    runtime_mapper,
                )
                row["elapsed_seconds"] = time.perf_counter() - started
                append_jsonl_durable(handle, row)
            except Exception as error:
                _atomic_json(
                    failure_path,
                    {
                        "schema": "heterofold-longbench-failure.v1",
                        "identity": identity,
                        "case": {
                            "index": index,
                            "id": case["id"],
                            "dataset": case["dataset"],
                            "case_sha256": case["case_sha256"],
                        },
                        "error": {"type": type(error).__name__, "message": str(error)},
                        "traceback": traceback.format_exc(),
                    },
                )
                raise
            completed[str(case["id"])] = row
            print(f"[benchmark-qa] {index}/{len(cases)} {case['dataset']} {case['id'][:12]}", flush=True)

    ordered = [completed[str(case["id"])] for case in cases]
    report = {
        "schema": "heterofold-longbench-qa-report.v1",
        "identity": identity,
        "scope": identity["scope"],
        "deviations": [
            "Two of nine paper benchmark suites only; not a full HeteroFold benchmark replication.",
            "Batch size 1 and SDPA; the paper's latency setup uses batch size 2 and FlashAttention-2.",
            *(
                ["Folded checkpoint and mapper runtime use FP32, while the paper reports BF16 mapper storage and features."]
                if map_runtime["name"] == "cpu-fp32"
                else ["The folded checkpoint has FP32 provenance; maps are cast once at load and execute with BF16 storage and features on the receiver device."]
            ),
            *( ["Greedy decoding is an explicit deviation from Appendix A.1 paper sampling."]
               if generation_protocol["name"] == "greedy" else [] ),
        ],
        "decoding_protocol": generation_protocol,
        "map_runtime": map_runtime,
        "unknowns": [
            "Appendix A.1 does not publish the random seed or sampling RNG implementation."
        ],
        "helper_compatibility": {
            "existing_qa_helper": "incompatible with folded-only checkpoint and per-task token caps",
            "benchmark_lane": "separate paired generator; core capture/alignment/cache primitives reused without modifying heterofold.py",
        },
        "scores": score_generations(
            ordered,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        ),
        "generations": file_metadata(args.output),
        "case_count": len(ordered),
    }
    _atomic_json(args.report, report)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="freeze official Qasper/HotpotQA cases")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--revision", default="main")
    prepare.add_argument("--cache-dir")
    prepare.add_argument(
        "--limit", type=int,
        help="SMOKE ONLY: retain at most this many rows per dataset instead of all 200",
    )
    prepare.set_defaults(func=_prepare)

    run = subparsers.add_parser("run", help="run native/mapped/no-context paired generations")
    run.add_argument("--cases", type=Path, required=True)
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--folded-map", type=Path, required=True)
    run.add_argument("--sender-model", required=True)
    run.add_argument("--receiver-model", required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--report", type=Path, required=True)
    run.add_argument("--sender-device", default="cuda:0")
    run.add_argument("--receiver-device", default="cuda:1")
    run.add_argument(
        "--map-runtime", choices=MAP_RUNTIMES, default="cpu-fp32",
        help=(
            "cpu-fp32 preserves the legacy quality mapper; receiver-bf16 casts folded "
            "maps once and keeps them on the receiver device"
        ),
    )
    run.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    run.add_argument("--bootstrap-seed", type=int, default=DEFAULT_SEED)
    run.add_argument(
        "--decoding", choices=("paper-sampling", "greedy"), default="paper-sampling",
        help="paper-sampling matches Appendix A.1; greedy is an explicit deviation",
    )
    run.add_argument("--generation-seed", type=int, default=DEFAULT_GENERATION_SEED)
    run.add_argument(
        "--limit", type=int,
        help="SMOKE ONLY: run at most this many frozen rows per dataset",
    )
    run.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    run.set_defaults(func=_run)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
