# pyright: reportMissingImports=false
"""Qwen3-32B -> 8B residual task-quality runner.

Public CLI:
  python -m router.research.real_kv_transfer.qwen3_32b_to_8b_residual_quality run \
    --mapper artifacts/qwen3-32b-to-8b-20260825T212500Z/fit/mapper-k2.safetensors \
    --residual-checkpoint results/.../selected-checkpoint.pt \
    --output-dir results/.../quality/stage-c

This runner intentionally excludes any direct source-cache decode arm.  Qwen3-32B
and Qwen3-8B do not have equal decoder layer counts, so the only transfer arms
are the frozen k=2 ridge mapper and the trained residual on top of that ridge
cache.  Native 8B and native 32B are evaluated as references on the same frozen
HellaSwag and PIQA examples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

from .config import load_config
from .data import select_deterministic_samples
from .functional_benchmark_runner import file_sha256
from .mapper import TransferMapArtifact, load_mapper_artifact, map_source_cache_to_target_cache
from .modeling import PinnedCheckpoint, QwenRotaryAdapter, load_pinned_checkpoint
from .pipeline import _model_device, _runtime_dtype, _torch
from .residual_rollout import (
    SameLayerLowRankKVResidual,
    _apply_residual_to_base,
    _cache_to_device,
    _source_cache_rope_for_device,
    load_residual_for_inference,
)
from .ruler_recall import atomic_write_json, atomic_write_jsonl, read_jsonl
from .ruler_recall_runner import _consume_probe, token_ids_sha256

CASE_SCHEMA = "qwen3-32b-to-8b-residual-quality-case/v1"
RESULT_SCHEMA = "qwen3-32b-to-8b-residual-quality-result/v1"
REPORT_SCHEMA = "qwen3-32b-to-8b-residual-quality-report/v1"
DEFAULT_CONFIG = Path("configs/kv-transfer/qwen3-32b-to-8b.yaml")
DEFAULT_BOOTSTRAP_SAMPLES = 10_000
TASKS = ("hellaswag", "piqa")
VARIANTS = ("native_8b", "ridge_k2", "residual", "native_32b")
TRANSFER_VARIANTS = ("ridge_k2", "residual")

TaskName = Literal["hellaswag", "piqa"]
DatasetLoader = Callable[..., Iterable[Mapping[str, Any]]]


def stable_json_sha256(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _model_pin(pin: Any) -> PinnedCheckpoint:
    return PinnedCheckpoint(model_id=pin.model_id, revision=pin.revision)


def _runtime_local_files_only(cfg: Any) -> bool:
    runtime = getattr(cfg, "runtime", None)
    return bool(getattr(runtime, "local_files_only", True)) if runtime is not None else True


def _runtime_attention_implementation(cfg: Any) -> str | None:
    runtime = getattr(cfg, "runtime", None)
    value = getattr(runtime, "attention_implementation", None) if runtime is not None else None
    return str(value) if value else None


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def _label_to_choice(label: int) -> str:
    if label < 0 or label >= 26:
        raise ValueError("multiple-choice label must be in 0..25")
    return chr(ord("A") + label)


def build_prompt(task: str, stem: str, choices: Sequence[str]) -> tuple[str, str]:
    cleaned = [str(choice).strip() for choice in choices]
    if task == "hellaswag":
        if len(cleaned) != 4:
            raise ValueError("HellaSwag cases require exactly four choices")
        header = "Complete the context by choosing the most plausible continuation."
    elif task == "piqa":
        if len(cleaned) != 2:
            raise ValueError("PIQA cases require exactly two choices")
        header = "Choose the more plausible solution."
    else:
        raise ValueError(f"unsupported task: {task}")
    options = "\n".join(f"{_label_to_choice(index)}. {choice}" for index, choice in enumerate(cleaned))
    prompt = (
        f"{header}\n"
        "Return only the letter of the correct option.\n\n"
        f"Context:\n{str(stem).strip()}\n\n"
        f"{options}\n\nAnswer:"
    )
    # Consume a literal space before scoring the bare A/B/C/D token.  This keeps
    # the final decision a single constrained greedy token for Qwen tokenizers.
    return prompt, " "


def freeze_task_cases(
    task: TaskName,
    pin: Any,
    records: Iterable[Mapping[str, Any]],
    *,
    count: int,
) -> list[dict[str, Any]]:
    metadata_keys = ("endings", "label") if task == "hellaswag" else ("sol1", "sol2", "label")
    selected = select_deterministic_samples(
        records,
        dataset_name=pin.dataset_id,
        split=pin.split,
        count=count,
        text_key=pin.text_key,
        id_key=pin.id_key,
        namespace=f"qwen3-kv-transfer-{task}-v1",
        metadata_keys=metadata_keys,
    )
    cases: list[dict[str, Any]] = []
    for sample in selected.samples:
        if task == "hellaswag":
            choices = [str(value) for value in sample.metadata["endings"]]
        else:
            choices = [str(sample.metadata["sol1"]), str(sample.metadata["sol2"])]
        label = int(sample.metadata["label"])
        if label < 0 or label >= len(choices):
            raise ValueError(f"{sample.exact_id}: label {label} outside {len(choices)} choices")
        prompt, probe = build_prompt(task, sample.text, choices)
        case = {
            "schema_version": CASE_SCHEMA,
            "id": sample.exact_id,
            "exact_id": sample.exact_id,
            "task": task,
            "dataset_name": sample.dataset_name,
            "dataset_revision": pin.revision,
            "split": sample.split,
            "row_index": sample.row_index,
            "example_id": sample.example_id,
            "content_hash": sample.content_hash,
            "selection_key": sample.selection_key,
            "prompt": prompt,
            "probe": probe,
            "prompt_sha256": text_sha256(prompt + probe),
            "stem_sha256": sample.content_hash,
            "choices": choices,
            "choice_labels": [_label_to_choice(index) for index in range(len(choices))],
            "label": label,
            "expected_choice": _label_to_choice(label),
            "row_metadata_sha256": stable_json_sha256(sample.metadata),
        }
        case["case_sha256"] = stable_json_sha256(case)
        cases.append(case)
    return cases


def freeze_cases(
    cfg: Any,
    *,
    hellaswag_examples: int | None = None,
    piqa_examples: int | None = None,
    dataset_loader: DatasetLoader | None = None,
) -> list[dict[str, Any]]:
    loader = dataset_loader
    if loader is None:
        from datasets import load_dataset  # type: ignore

        loader = load_dataset
    specs: tuple[tuple[TaskName, Any, int], ...] = (
        ("hellaswag", cfg.data.hellaswag, int(hellaswag_examples or cfg.data.hellaswag_examples)),
        ("piqa", cfg.data.piqa, int(piqa_examples or cfg.data.piqa_examples)),
    )
    cases: list[dict[str, Any]] = []
    for task, pin, count in specs:
        if count <= 0:
            raise ValueError(f"{task} example count must be positive")
        dataset = loader(pin.dataset_id, name=pin.name, split=pin.split, revision=pin.revision)
        cases.extend(freeze_task_cases(task, pin, dataset, count=count))
    validate_cases(cases)
    return cases


def validate_cases(cases: Sequence[Mapping[str, Any]]) -> None:
    if not cases:
        raise ValueError("at least one frozen case is required")
    seen: set[str] = set()
    for case in cases:
        if case.get("schema_version") != CASE_SCHEMA:
            raise ValueError("unsupported case schema_version")
        cid = str(case.get("id") or case.get("exact_id"))
        if not cid:
            raise ValueError("case is missing id/exact_id")
        if cid in seen:
            raise ValueError(f"duplicate frozen case id: {cid}")
        seen.add(cid)
        task = str(case.get("task"))
        if task not in TASKS:
            raise ValueError(f"unsupported task: {task}")
        labels = case.get("choice_labels")
        expected = case.get("expected_choice")
        if not isinstance(labels, list) or expected not in labels:
            raise ValueError(f"{cid}: expected_choice must be one of choice_labels")
        choices = case.get("choices")
        if not isinstance(choices, list) or len(choices) != len(labels):
            raise ValueError(f"{cid}: choices and choice_labels must align")
        if not isinstance(case.get("prompt"), str) or not isinstance(case.get("probe"), str):
            raise ValueError(f"{cid}: prompt and probe must be strings")


def cases_manifest(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    validate_cases(cases)
    by_task: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        by_task[str(case["task"])].append(str(case["id"]))
    ids = [str(case["id"]) for case in cases]
    return {
        "schema_version": "qwen3-32b-to-8b-residual-quality-freeze/v1",
        "case_schema": CASE_SCHEMA,
        "case_count": len(cases),
        "task_counts": {task: len(by_task.get(task, [])) for task in TASKS},
        "ids": ids,
        "ids_by_task": {task: by_task.get(task, []) for task in TASKS},
        "ids_sha256": stable_json_sha256(ids),
        "cases_sha256": stable_json_sha256(list(cases)),
        "selector_namespaces": {task: f"qwen3-kv-transfer-{task}-v1" for task in TASKS},
    }


def write_cases(cases: Sequence[Mapping[str, Any]], cases_path: Path, manifest_path: Path) -> None:
    validate_cases(cases)
    atomic_write_jsonl(cases_path, cases)
    atomic_write_json(manifest_path, cases_manifest(cases))


def _encode_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    try:
        encoded = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
        ids = [int(token) for token in encoded["input_ids"]]
        offsets = [tuple(int(value) for value in pair) for pair in encoded["offset_mapping"]]
    except (KeyError, TypeError, ValueError, NotImplementedError):
        return [], []
    return (ids, offsets) if len(ids) == len(offsets) else ([], [])


def encode_boundary(tokenizer: Any, prefix_text: str, probe_text: str) -> tuple[list[int], list[int]]:
    full_text = prefix_text + probe_text
    boundary = len(prefix_text)
    full_ids, offsets = _encode_with_offsets(tokenizer, full_text)
    if full_ids:
        split_at = next(
            (
                index
                for index, (start, end) in enumerate(offsets)
                if end > boundary or start >= boundary > 0
            ),
            None,
        )
        if split_at is not None and 0 < split_at < len(full_ids):
            return full_ids[:split_at], full_ids[split_at:]
    prefix_ids = [int(token) for token in tokenizer.encode(prefix_text, add_special_tokens=True)]
    probe_ids = [int(token) for token in tokenizer.encode(probe_text, add_special_tokens=False)]
    full_ids = [int(token) for token in tokenizer.encode(full_text, add_special_tokens=True)]
    if not prefix_ids or not probe_ids:
        raise ValueError("tokenizer produced empty prefix or probe")
    if prefix_ids + probe_ids != full_ids:
        raise ValueError("separately tokenized prefix and probe do not reconstruct canonical tokens")
    return prefix_ids, probe_ids


def choice_token_ids(tokenizer: Any, labels: Sequence[str]) -> dict[str, int]:
    ids: dict[str, int] = {}
    for label in labels:
        encoded = [int(token) for token in tokenizer.encode(str(label), add_special_tokens=False)]
        if len(encoded) != 1:
            raise ValueError(f"choice label {label!r} is not one tokenizer token")
        ids[str(label)] = encoded[0]
    return ids


def argmax_choice(logits: Any, choice_ids: Mapping[str, int]) -> tuple[str, dict[str, float]]:
    if not choice_ids:
        raise ValueError("choice_ids must not be empty")
    scores = {label: _logit_value(logits, token_id) for label, token_id in choice_ids.items()}
    # dict insertion order preserves A/B/C/D tie-breaking.
    return max(scores, key=scores.__getitem__), scores


def _logit_value(logits: Any, token_id: int) -> float:
    value = logits[0, token_id] if hasattr(logits, "__getitem__") else logits
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    float_fn = getattr(value, "float", None)
    if callable(float_fn):
        value = float_fn()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    item = getattr(value, "item", None)
    return float(item() if callable(item) else value)


def _prefill_logits(model: Any, input_ids: Any) -> Any:
    torch = _torch()
    with torch.inference_mode():
        output = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    return output.logits[:, -1, :].detach()


def _prefill_cache(model: Any, input_ids: Any) -> Any:
    torch = _torch()
    with torch.inference_mode():
        output = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    return output.past_key_values


def _legacy_tuple(layers: Sequence[Any]) -> tuple[Any, ...]:
    return tuple((layer.keys, layer.values) for layer in layers)


def _run_one_case(
    case: Mapping[str, Any],
    *,
    source_model: Any,
    target_model: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    mapper: TransferMapArtifact,
    source_rope: Any,
    target_rope: Any,
    residual: SameLayerLowRankKVResidual,
    residual_base_mode: Literal["ridge"],
    residual_feature_mode: str,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    torch = _torch()
    source_device = _model_device(source_model)
    target_device = _model_device(target_model)
    cid = str(case["id"])
    sprefix, sprobe = encode_boundary(source_tokenizer, str(case["prompt"]), str(case["probe"]))
    tprefix, tprobe = encode_boundary(target_tokenizer, str(case["prompt"]), str(case["probe"]))
    if sprefix != tprefix or sprobe != tprobe:
        raise ValueError(f"{cid}: source and target token IDs differ for frozen prompt/probe")
    labels = [str(label) for label in case["choice_labels"]]
    source_choices = choice_token_ids(source_tokenizer, labels)
    target_choices = choice_token_ids(target_tokenizer, labels)
    if source_choices != target_choices:
        raise ValueError(f"{cid}: source and target choice token IDs differ")

    source_prefix = torch.tensor([sprefix], device=source_device, dtype=torch.long)
    source_full = torch.tensor([sprefix + sprobe], device=source_device, dtype=torch.long)
    target_full = torch.tensor([tprefix + tprobe], device=target_device, dtype=torch.long)
    target_probe = torch.tensor([tprobe], device=target_device, dtype=torch.long)
    positions = torch.arange(len(tprefix), device=target_device, dtype=torch.long)

    native8_logits = _prefill_logits(target_model, target_full)
    native32_logits = _prefill_logits(source_model, source_full)
    source_cache = _prefill_cache(source_model, source_prefix)
    source_cache_on_target = _cache_to_device(source_cache, target_device)
    mapping_source_rope = _source_cache_rope_for_device(
        source_model=source_model,
        target_model=target_model,
        source_rope=source_rope,
        target_rope=target_rope,
        source_device=str(source_device),
        target_device=str(target_device),
    )
    mapped_layers = map_source_cache_to_target_cache(
        source_cache_on_target,
        mapper,
        positions=positions,
        source_rope=mapping_source_rope,
        target_rope=target_rope,
    )
    ridge_logits, _ridge_cache = _consume_probe(target_model, target_probe, _legacy_tuple(mapped_layers))
    residual_layers = _apply_residual_to_base(
        mapped_layers,
        residual,
        positions=positions,
        base_mode=residual_base_mode,
        source_rope=mapping_source_rope,
        target_rope=target_rope,
        source_cache=source_cache_on_target,
        target_cache=None,
        feature_mode=residual_feature_mode,  # type: ignore[arg-type]
    )
    residual_logits, _residual_cache = _consume_probe(target_model, target_probe, _legacy_tuple(residual_layers))

    logits_by_variant = {
        "native_8b": native8_logits,
        "ridge_k2": ridge_logits,
        "residual": residual_logits,
        "native_32b": native32_logits,
    }
    expected = str(case["expected_choice"])
    variants: dict[str, Any] = {}
    for variant in VARIANTS:
        choice, scores = argmax_choice(logits_by_variant[variant], target_choices)
        variants[variant] = {
            "predicted_choice": choice,
            "correct": choice == expected,
            "choice_logits": scores,
        }
    row = {
        "schema_version": RESULT_SCHEMA,
        "case_schema": case.get("schema_version"),
        "case_id": cid,
        "exact_id": case.get("exact_id", cid),
        "task": case["task"],
        "expected_choice": expected,
        "choice_labels": labels,
        "prompt_sha256": case["prompt_sha256"],
        "case_sha256": case.get("case_sha256"),
        "prefix_token_count": len(tprefix),
        "probe_token_count": len(tprobe),
        "prefix_token_sha256": token_ids_sha256(tprefix),
        "probe_token_sha256": token_ids_sha256(tprobe),
        "choice_token_ids": target_choices,
        "decoding": "constrained_greedy_choice_token",
        "variants": variants,
        **provenance,
    }
    return row


def validate_residual_metadata(
    metadata: Mapping[str, Any],
    *,
    feature_mode: str | None = None,
    rank: int | None = None,
    require_base_mode: Literal["ridge"] = "ridge",
) -> None:
    base_mode = metadata.get("base_mode")
    if base_mode != require_base_mode:
        raise ValueError(f"residual checkpoint base_mode {base_mode!r} is not deployable for this runner; expected 'ridge'")
    observed_feature = str(metadata.get("feature_mode", "base"))
    if observed_feature == "oracle_residual":
        raise ValueError("oracle_residual checkpoints consume target cache and cannot be task-evaluated")
    if feature_mode is not None and observed_feature != feature_mode:
        raise ValueError(f"checkpoint feature_mode {observed_feature!r} does not match {feature_mode!r}")
    architecture = metadata.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("checkpoint architecture metadata is missing")
    if rank is not None and int(architecture.get("rank", -1)) != int(rank):
        raise ValueError(f"checkpoint rank {architecture.get('rank')!r} does not match {rank!r}")


def _validate_mapper_is_k2(args: argparse.Namespace) -> None:
    if args.mapper_rank != 2:
        raise ValueError("this public path is frozen to the ridge k=2 comparator; pass --mapper-rank 2")


def run_cases(
    *,
    cases: Sequence[Mapping[str, Any]],
    results_path: Path,
    source_model: Any,
    target_model: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    mapper: TransferMapArtifact,
    source_rope: Any,
    target_rope: Any,
    residual: SameLayerLowRankKVResidual,
    residual_metadata: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> list[dict[str, Any]]:
    validate_cases(cases)
    validate_residual_metadata(residual_metadata, require_base_mode="ridge")
    source_model.eval()
    target_model.eval()
    rows: list[dict[str, Any]] = []
    residual_feature_mode = str(residual_metadata.get("feature_mode", "base"))
    for case in cases:
        row = _run_one_case(
            case,
            source_model=source_model,
            target_model=target_model,
            source_tokenizer=source_tokenizer,
            target_tokenizer=target_tokenizer,
            mapper=mapper,
            source_rope=source_rope,
            target_rope=target_rope,
            residual=residual,
            residual_base_mode="ridge",
            residual_feature_mode=residual_feature_mode,
            provenance=provenance,
        )
        rows.append(row)
        atomic_write_jsonl(results_path, rows)
        torch = _torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows


def _correct(row: Mapping[str, Any], variant: str) -> bool:
    return bool(row["variants"][variant]["correct"])


def bootstrap_paired_ci(
    pairs: Sequence[tuple[bool, bool]],
    *,
    seed: int,
    samples: int,
) -> dict[str, float | int | None]:
    if not pairs:
        return {"estimate": None, "lower": None, "upper": None, "samples": samples, "n": 0}
    diffs = [float(int(a) - int(b)) for a, b in pairs]
    estimate = sum(diffs) / len(diffs)
    if samples <= 0:
        return {"estimate": estimate, "lower": None, "upper": None, "samples": samples, "n": len(pairs)}
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(samples):
        total = 0.0
        for _index in range(len(diffs)):
            total += diffs[rng.randrange(len(diffs))]
        draws.append(total / len(diffs))
    draws.sort()
    lower = draws[int(0.025 * len(draws))]
    upper = draws[max(0, int(0.975 * len(draws)) - 1)]
    return {"estimate": estimate, "lower": lower, "upper": upper, "samples": samples, "n": len(pairs)}


def score_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    bootstrap_seed: int = 20260825,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    if not rows:
        raise ValueError("at least one result row is required")
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("schema_version") != RESULT_SCHEMA:
            raise ValueError("unsupported result schema_version")
        for variant in VARIANTS:
            if variant not in row.get("variants", {}):
                raise ValueError(f"{row.get('case_id')}: missing variant {variant}")
        by_task[str(row["task"])].append(row)

    def summarize(subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        per_variant = {}
        for variant in VARIANTS:
            correct = sum(_correct(row, variant) for row in subset)
            per_variant[variant] = {
                "total": len(subset),
                "correct": correct,
                "accuracy": correct / len(subset),
            }
        paired = {
            "residual_minus_native_8b": bootstrap_paired_ci(
                [(_correct(row, "residual"), _correct(row, "native_8b")) for row in subset],
                seed=bootstrap_seed,
                samples=bootstrap_samples,
            ),
            "residual_minus_ridge_k2": bootstrap_paired_ci(
                [(_correct(row, "residual"), _correct(row, "ridge_k2")) for row in subset],
                seed=bootstrap_seed + 1,
                samples=bootstrap_samples,
            ),
            "ridge_k2_minus_native_8b": bootstrap_paired_ci(
                [(_correct(row, "ridge_k2"), _correct(row, "native_8b")) for row in subset],
                seed=bootstrap_seed + 2,
                samples=bootstrap_samples,
            ),
            "native_32b_minus_native_8b": bootstrap_paired_ci(
                [(_correct(row, "native_32b"), _correct(row, "native_8b")) for row in subset],
                seed=bootstrap_seed + 3,
                samples=bootstrap_samples,
            ),
        }
        native_gap = per_variant["native_32b"]["accuracy"] - per_variant["native_8b"]["accuracy"]
        residual_gain = per_variant["residual"]["accuracy"] - per_variant["native_8b"]["accuracy"]
        ridge_gain = per_variant["ridge_k2"]["accuracy"] - per_variant["native_8b"]["accuracy"]
        return {
            "case_count": len(subset),
            "variants": per_variant,
            "paired_accuracy_deltas": paired,
            "gap_recovery_vs_native_8b_to_32b": None if native_gap <= 0 else residual_gain / native_gap,
            "ridge_gap_recovery_vs_native_8b_to_32b": None if native_gap <= 0 else ridge_gain / native_gap,
        }

    disagreements = []
    for row in rows:
        predictions = {variant: row["variants"][variant]["predicted_choice"] for variant in VARIANTS}
        if len(set(predictions.values())) > 1:
            disagreements.append(
                {
                    "case_id": row["case_id"],
                    "task": row["task"],
                    "expected_choice": row["expected_choice"],
                    "predictions": predictions,
                    "correct": {variant: _correct(row, variant) for variant in VARIANTS},
                }
            )
    return {
        "schema_version": REPORT_SCHEMA,
        "result_schema": RESULT_SCHEMA,
        "case_count": len(rows),
        "task_counts": {task: len(by_task.get(task, [])) for task in TASKS},
        "variants": list(VARIANTS),
        "overall": summarize(rows),
        "tasks": {task: summarize(by_task[task]) for task in TASKS if by_task.get(task)},
        "disagreements": disagreements,
        "scoring": {
            "method": "constrained greedy multiple-choice token argmax",
            "paired_bootstrap_seed": bootstrap_seed,
            "paired_bootstrap_samples": bootstrap_samples,
        },
    }


def build_provenance(
    *,
    cfg: Any,
    config_path: Path,
    mapper_path: Path,
    residual_checkpoint: Path,
    residual_metadata: Mapping[str, Any],
    source_device: str,
    target_device: str,
    dtype: str,
    mapper_rank: int,
) -> dict[str, Any]:
    return {
        "source_model_id": cfg.source.model_id,
        "source_revision": cfg.source.revision,
        "target_model_id": cfg.target.model_id,
        "target_revision": cfg.target.revision,
        "source_device": source_device,
        "target_device": target_device,
        "runtime_dtype": dtype,
        "attention_implementation": _runtime_attention_implementation(cfg) or "unknown",
        "torch_version": str(_torch().__version__),
        "transformers_version": _package_version("transformers"),
        "config_path": str(config_path),
        "config_sha256": file_sha256(config_path),
        "mapper_path": str(mapper_path.resolve()),
        "mapper_rank": mapper_rank,
        "mapper_sha256": file_sha256(mapper_path),
        "residual_checkpoint_path": str(residual_checkpoint.resolve()),
        "residual_checkpoint_sha256": file_sha256(residual_checkpoint),
        "residual_checkpoint_step": residual_metadata.get("step"),
        "residual_scale": residual_metadata.get("residual_scale"),
        "checkpoint_base_mode": residual_metadata.get("base_mode"),
        "checkpoint_feature_mode": residual_metadata.get("feature_mode"),
        "checkpoint_architecture": residual_metadata.get("architecture"),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    _validate_mapper_is_k2(args)
    cfg = load_config(args.config)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    cases_path = args.cases or (output_dir / "frozen-cases.jsonl")
    manifest_path = args.manifest or (output_dir / "frozen-manifest.json")
    results_path = args.results or (output_dir / "paired-results.jsonl")
    report_path = args.report or (output_dir / "quality-report.json")

    if args.cases is not None:
        cases = read_jsonl(args.cases)
        validate_cases(cases)
        atomic_write_json(manifest_path, cases_manifest(cases))
    else:
        cases = freeze_cases(
            cfg,
            hellaswag_examples=args.hellaswag_examples,
            piqa_examples=args.piqa_examples,
        )
        write_cases(cases, cases_path, manifest_path)

    common_model_kwargs: dict[str, Any] = {
        "cache_dir": os.environ.get("HF_HUB_CACHE"),
        "token": os.environ.get("HF_TOKEN"),
        "torch_dtype": args.dtype,
        "local_files_only": _runtime_local_files_only(cfg),
    }
    attention_impl = _runtime_attention_implementation(cfg)
    if attention_impl:
        common_model_kwargs["extra_model_kwargs"] = {"attn_implementation": attention_impl}
    source_loaded = load_pinned_checkpoint(
        _model_pin(cfg.source), device_map={"": args.source_device}, **common_model_kwargs
    )
    target_loaded = load_pinned_checkpoint(
        _model_pin(cfg.target), device_map={"": args.target_device}, **common_model_kwargs
    )
    torch = _torch()
    dtype = _runtime_dtype(cfg)
    mapper = load_mapper_artifact(args.mapper, device=args.target_device, dtype=dtype)
    mapper_digest = file_sha256(args.mapper)
    residual, residual_metadata = load_residual_for_inference(
        args.residual_checkpoint,
        torch=torch,
        device=args.target_device,
        dtype=dtype,
        base_mode="ridge",
        feature_mode=args.feature_mode,
        mapper_digest=mapper_digest,
        residual_scale=args.residual_scale,
    )
    validate_residual_metadata(residual_metadata, feature_mode=args.feature_mode, rank=args.rank)
    provenance = build_provenance(
        cfg=cfg,
        config_path=args.config,
        mapper_path=args.mapper,
        residual_checkpoint=args.residual_checkpoint,
        residual_metadata=residual_metadata,
        source_device=args.source_device,
        target_device=args.target_device,
        dtype=args.dtype,
        mapper_rank=args.mapper_rank,
    )
    rows = run_cases(
        cases=cases,
        results_path=results_path,
        source_model=source_loaded.model,
        target_model=target_loaded.model,
        source_tokenizer=source_loaded.tokenizer,
        target_tokenizer=target_loaded.tokenizer,
        mapper=mapper,
        source_rope=QwenRotaryAdapter(source_loaded.model),
        target_rope=QwenRotaryAdapter(target_loaded.model),
        residual=residual,
        residual_metadata=residual_metadata,
        provenance=provenance,
    )
    report = score_rows(
        rows,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_samples=args.bootstrap_samples,
    )
    report["artifacts"] = {
        "cases": str(cases_path),
        "manifest": str(manifest_path),
        "paired_results": str(results_path),
        "report": str(report_path),
    }
    report["provenance"] = provenance
    atomic_write_json(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_parser = sub.add_parser("run", help="run frozen HellaSwag/PIQA quality on split GPUs")
    run_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    run_parser.add_argument("--mapper", type=Path, required=True, help="frozen ridge k=2 mapper artifact")
    run_parser.add_argument("--mapper-rank", type=int, default=2, help="must be 2 for the frozen ridge comparator")
    run_parser.add_argument("--residual-checkpoint", type=Path, required=True)
    run_parser.add_argument("--output-dir", type=Path, required=True)
    run_parser.add_argument("--cases", type=Path, default=None, help="pre-frozen cases JSONL; otherwise write frozen cases")
    run_parser.add_argument("--manifest", type=Path, default=None)
    run_parser.add_argument("--results", type=Path, default=None)
    run_parser.add_argument("--report", type=Path, default=None)
    run_parser.add_argument("--hellaswag-examples", type=int, default=None)
    run_parser.add_argument("--piqa-examples", type=int, default=None)
    run_parser.add_argument("--feature-mode", choices=("base", "source", "source_minus_base", "source_base"), default=None)
    run_parser.add_argument("--rank", type=int, default=None, help="optional checkpoint rank assertion")
    run_parser.add_argument("--residual-scale", type=float, default=None, help="override packaged residual scale for inference")
    run_parser.add_argument("--source-device", default="cuda:0")
    run_parser.add_argument("--target-device", default="cuda:1")
    run_parser.add_argument("--dtype", default="bfloat16")
    run_parser.add_argument("--bootstrap-seed", type=int, default=20260825)
    run_parser.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)

    freeze_parser = sub.add_parser("freeze", help="write the exact frozen HellaSwag/PIQA case IDs only")
    freeze_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    freeze_parser.add_argument("--cases", type=Path, required=True)
    freeze_parser.add_argument("--manifest", type=Path, required=True)
    freeze_parser.add_argument("--hellaswag-examples", type=int, default=None)
    freeze_parser.add_argument("--piqa-examples", type=int, default=None)

    score_parser = sub.add_parser("score", help="score paired result JSONL without GPUs")
    score_parser.add_argument("--results", type=Path, required=True)
    score_parser.add_argument("--report", type=Path, required=True)
    score_parser.add_argument("--bootstrap-seed", type=int, default=20260825)
    score_parser.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "run":
        report = run(args)
        print(
            json.dumps(
                {
                    "status": "complete",
                    "case_count": report["case_count"],
                    "report": report["artifacts"]["report"],
                    "paired_results": report["artifacts"]["paired_results"],
                },
                sort_keys=True,
            )
        )
        return 0
    if args.cmd == "freeze":
        cfg = load_config(args.config)
        cases = freeze_cases(
            cfg,
            hellaswag_examples=args.hellaswag_examples,
            piqa_examples=args.piqa_examples,
        )
        write_cases(cases, args.cases, args.manifest)
        print(json.dumps({"status": "complete", "case_count": len(cases), "cases": str(args.cases)}, sort_keys=True))
        return 0
    if args.cmd == "score":
        report = score_rows(
            read_jsonl(args.results),
            bootstrap_seed=args.bootstrap_seed,
            bootstrap_samples=args.bootstrap_samples,
        )
        atomic_write_json(args.report, report)
        print(json.dumps({"status": "complete", "case_count": report["case_count"], "report": str(args.report)}, sort_keys=True))
        return 0
    raise AssertionError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
