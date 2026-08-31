# pyright: reportMissingImports=false
"""Evaluate a configured mapped Qwen3 cache pair on frozen MC tasks.

Example:
  python -m router.research.real_kv_transfer.qwen3_8b_to_32b_fp8_mc_quality \
    --mapper artifacts/mapper.safetensors --output results/mc-quality.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .cache_adapter import slice_cache
from .config import load_config
from .data import select_deterministic_samples
from .functional_benchmark_runner import file_sha256
from .mapper import load_mapper_artifact
from .modeling import PinnedCheckpoint, QwenRotaryAdapter, load_pinned_checkpoint
from .qwen3_speculative_greedy_benchmark import (
    HfGreedyBackend,
    _mapped_states,
    _token_ids,
    _tokenize,
)
from .residual_rollout import _source_cache_rope_for_device
from .ruler_recall import atomic_write_json
from .ruler_recall_runner import token_ids_sha256

SCHEMA = "qwen3-8b-to-32b-fp8-mc-quality/v1"
CASE_SCHEMA = "qwen3-8b-to-32b-fp8-mc-case/v1"
DEFAULT_CONFIG = Path("configs/kv-transfer/qwen3-8b-to-32b-fp8.yaml")
ARMS = ("native_8b", "mapped_32b_fp8", "native_32b_fp8")
TASKS = ("hellaswag", "piqa")
DatasetLoader = Callable[..., Iterable[Mapping[str, Any]]]
ExclusionsByTask = Mapping[str, set[str] | frozenset[str]]


def stable_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_excluded_cases(
    path: Path,
) -> tuple[dict[str, frozenset[str]], dict[str, Any]]:
    """Load task-scoped content hashes from a prior result or frozen-case file."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"unable to read exclusion cases file {path}: {exc}") from exc
    try:
        document = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid exclusion cases file {path}: expected JSON") from exc

    if isinstance(document, list):
        records = document
    elif isinstance(document, dict) and isinstance(document.get("rows"), list):
        records = document["rows"]
    elif isinstance(document, dict) and isinstance(document.get("cases"), list):
        records = document["cases"]
    elif isinstance(document, dict) and "task" in document:
        records = [document]
    else:
        raise ValueError(
            f"invalid exclusion cases file {path}: expected cases, rows, or a case list"
        )
    if not records:
        raise ValueError(f"invalid exclusion cases file {path}: no cases found")

    by_task: dict[str, set[str]] = {task: set() for task in TASKS}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"invalid exclusion case at index {index}: expected object")
        task = record.get("task")
        content_hash = record.get("content_hash")
        if task not in TASKS or not isinstance(content_hash, str) or not content_hash:
            raise ValueError(
                f"invalid exclusion case at index {index}: task/content_hash required"
            )
        by_task[str(task)].add(content_hash)

    frozen = {task: frozenset(hashes) for task, hashes in by_task.items()}
    provenance = {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "count": sum(len(hashes) for hashes in frozen.values()),
        "count_by_task": {task: len(frozen[task]) for task in TASKS},
    }
    return frozen, provenance


def _case_prompt(task: str, stem: str) -> str:
    if task == "hellaswag":
        return str(stem).strip()
    if task == "piqa":
        return f"Goal: {str(stem).strip()}\nSolution:"
    raise ValueError(f"unsupported task: {task}")


def freeze_task_cases(
    task: str,
    pin: Any,
    records: Iterable[Mapping[str, Any]],
    *,
    count: int,
    selection_namespace: str = "qwen3-8b-to-32b-fp8-full-choice",
    exclude_content_hashes: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    if task not in TASKS:
        raise ValueError(f"unsupported task: {task}")
    metadata_keys = (
        ("endings", "label") if task == "hellaswag" else ("sol1", "sol2", "label")
    )
    selected = select_deterministic_samples(
        records,
        dataset_name=pin.dataset_id,
        split=pin.split,
        count=count,
        text_key=pin.text_key,
        id_key=pin.id_key,
        namespace=f"{selection_namespace}-{task}-v1",
        metadata_keys=metadata_keys,
        exclude_content_hashes=exclude_content_hashes,
    )
    output: list[dict[str, Any]] = []
    for sample in selected.samples:
        raw = (
            sample.metadata["endings"]
            if task == "hellaswag"
            else (sample.metadata["sol1"], sample.metadata["sol2"])
        )
        choices = [" " + str(choice).strip() for choice in raw]
        label = int(sample.metadata["label"])
        if not 0 <= label < len(choices):
            raise ValueError(f"{sample.exact_id}: label outside choice range")
        case = {
            "schema_version": CASE_SCHEMA,
            "exact_id": sample.exact_id,
            "task": task,
            "dataset_id": sample.dataset_name,
            "dataset_revision": pin.revision,
            "split": sample.split,
            "row_index": sample.row_index,
            "example_id": sample.example_id,
            "content_hash": sample.content_hash,
            "selection_key": sample.selection_key,
            "prompt": _case_prompt(task, sample.text),
            "choices": choices,
            "label": label,
            "row_metadata_sha256": stable_sha256(sample.metadata),
        }
        case["prompt_sha256"] = hashlib.sha256(case["prompt"].encode()).hexdigest()
        case["case_sha256"] = stable_sha256(case)
        output.append(case)
    return output


def freeze_cases(
    cfg: Any,
    *,
    hellaswag_examples: int | None = None,
    piqa_examples: int | None = None,
    selection_namespace: str = "qwen3-8b-to-32b-fp8-full-choice",
    dataset_loader: DatasetLoader | None = None,
    exclude_content_hashes_by_task: ExclusionsByTask | None = None,
) -> list[dict[str, Any]]:
    if dataset_loader is None:
        from datasets import load_dataset  # type: ignore

        dataset_loader = load_dataset
    cases: list[dict[str, Any]] = []
    for task, pin, count in (
        (
            "hellaswag",
            cfg.data.hellaswag,
            hellaswag_examples or cfg.data.hellaswag_examples,
        ),
        ("piqa", cfg.data.piqa, piqa_examples or cfg.data.piqa_examples),
    ):
        if int(count) <= 0:
            raise ValueError(f"{task} example count must be positive")
        rows = dataset_loader(
            pin.dataset_id, name=pin.name, split=pin.split, revision=pin.revision
        )
        cases.extend(
            freeze_task_cases(
                task,
                pin,
                rows,
                count=int(count),
                selection_namespace=selection_namespace,
                exclude_content_hashes=(exclude_content_hashes_by_task or {}).get(task),
            )
        )
    validate_cases(cases)
    return cases


def validate_cases(cases: Sequence[Mapping[str, Any]]) -> None:
    if not cases:
        raise ValueError("at least one frozen case is required")
    seen: set[str] = set()
    for case in cases:
        cid = str(case.get("exact_id", ""))
        if case.get("schema_version") != CASE_SCHEMA or not cid:
            raise ValueError("invalid frozen case schema or exact_id")
        if cid in seen:
            raise ValueError(f"duplicate exact case ID: {cid}")
        seen.add(cid)
        choices = case.get("choices")
        label = case.get("label")
        if (
            case.get("task") not in TASKS
            or not isinstance(choices, list)
            or not choices
        ):
            raise ValueError(f"{cid}: invalid task or choices")
        if not isinstance(label, int) or not 0 <= label < len(choices):
            raise ValueError(f"{cid}: invalid label")
        expected_hash = stable_sha256(
            {key: value for key, value in case.items() if key != "case_sha256"}
        )
        if case.get("case_sha256") != expected_hash:
            raise ValueError(f"{cid}: case hash mismatch")


def canonical_tokens(
    tokenizer: Any, prompt: str, choice: str
) -> tuple[list[int], list[int]]:
    prompt_ids = [int(x) for x in tokenizer.encode(prompt, add_special_tokens=True)]
    full_ids = [
        int(x) for x in tokenizer.encode(prompt + choice, add_special_tokens=True)
    ]
    if (
        not prompt_ids
        or len(prompt_ids) < 2
        or full_ids[: len(prompt_ids)] != prompt_ids
    ):
        raise ValueError("choice does not preserve the canonical prompt token prefix")
    continuation = full_ids[len(prompt_ids) :]
    if not continuation:
        raise ValueError("choice tokenization is empty")
    return prompt_ids, continuation


def case_tokenization(
    case: Mapping[str, Any], source_tokenizer: Any, target_tokenizer: Any
) -> tuple[list[int], list[list[int]]]:
    prompt = str(case["prompt"])
    source: list[tuple[list[int], list[int]]] = [
        canonical_tokens(source_tokenizer, prompt, str(c)) for c in case["choices"]
    ]
    target = [
        canonical_tokens(target_tokenizer, prompt, str(c)) for c in case["choices"]
    ]
    if source != target:
        raise ValueError(f"{case['exact_id']}: source and target tokenizer IDs differ")
    prompts = {tuple(item[0]) for item in target}
    if len(prompts) != 1:
        raise ValueError(
            f"{case['exact_id']}: choices produced inconsistent prompt IDs"
        )
    return target[0][0], [item[1] for item in target]


def continuation_log_likelihood(
    model: Any,
    prefix_cache: Any,
    *,
    prefix_length: int,
    boundary_token: int,
    continuation_ids: Sequence[int],
    torch: Any,
    device: str,
) -> float:
    """Score all continuation tokens given a cache ending before boundary_token."""
    if not continuation_ids:
        raise ValueError("continuation_ids must not be empty")
    tokens = [int(boundary_token), *map(int, continuation_ids)]
    input_ids = torch.tensor([tokens], device=device, dtype=torch.long)
    positions = torch.arange(
        prefix_length, prefix_length + len(tokens), device=device, dtype=torch.long
    )
    with torch.inference_mode():
        output = model(
            input_ids=input_ids,
            past_key_values=prefix_cache,
            cache_position=positions,
            position_ids=positions.unsqueeze(0),
            use_cache=True,
            return_dict=True,
        )
        log_probs = output.logits[:, :-1, :].float().log_softmax(dim=-1)
        labels = torch.tensor(list(continuation_ids), device=device, dtype=torch.long)
        selected = log_probs[0, torch.arange(len(labels), device=device), labels]
    return float(selected.sum().detach().cpu().item())


def _fresh_prefix(cache: Any, length: int) -> Any:
    return slice_cache(cache, end=length, preserve_type=True)


def score_choices(
    model: Any,
    state: Any,
    *,
    prompt_ids: Sequence[int],
    choice_ids: Sequence[Sequence[int]],
    torch: Any,
    device: str,
) -> list[float]:
    prefix_length = len(prompt_ids) - 1
    return [
        continuation_log_likelihood(
            model,
            _fresh_prefix(state.cache, prefix_length),
            prefix_length=prefix_length,
            boundary_token=int(prompt_ids[-1]),
            continuation_ids=ids,
            torch=torch,
            device=device,
        )
        for ids in choice_ids
    ]


def aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot aggregate zero rows")
    totals: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for arm in ARMS:
            totals[str(row["task"])][arm].append(bool(row["arms"][arm]["correct"]))
            totals["overall"][arm].append(bool(row["arms"][arm]["correct"]))
    return {
        scope: {
            arm: {
                "correct": sum(values),
                "count": len(values),
                "accuracy": sum(values) / len(values),
            }
            for arm, values in arms.items()
        }
        for scope, arms in totals.items()
    }


def _pin(pin: Any) -> PinnedCheckpoint:
    return PinnedCheckpoint(model_id=pin.model_id, revision=pin.revision)


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def arm_semantics(cfg: Any) -> dict[str, dict[str, str]]:
    """Describe legacy arm keys using the configured source and target models."""
    note = "The arm key is retained for schema compatibility."
    return {
        "native_8b": {
            "role": "native_source",
            "model_id": cfg.source.model_id,
            "note": note,
        },
        "mapped_32b_fp8": {
            "role": "mapped_target_cache",
            "model_id": cfg.target.model_id,
            "cache_source_model_id": cfg.source.model_id,
            "note": note,
        },
        "native_32b_fp8": {
            "role": "native_target",
            "model_id": cfg.target.model_id,
            "note": note,
        },
    }


def effective_repair_suffix(
    *,
    prompt_tokens: int,
    repair_suffix_tokens: int,
    repair_suffix_fraction: float | None,
) -> int:
    """Resolve a repair policy while always retaining a non-empty mapped prefix."""
    prefix_tokens = prompt_tokens - 1
    if prefix_tokens < 1:
        raise ValueError("prompt must contain at least two tokens")
    requested = repair_suffix_tokens
    if repair_suffix_fraction is not None:
        requested = int(prefix_tokens * repair_suffix_fraction)
    return min(requested, prefix_tokens - 1)


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    validate_args(args)
    cfg = load_config(args.config)
    exclude_cases_file = getattr(args, "exclude_cases_file", None)
    exclusions: dict[str, frozenset[str]] | None = None
    exclusion_provenance: dict[str, Any] | None = None
    if exclude_cases_file is not None:
        exclusions, exclusion_provenance = load_excluded_cases(exclude_cases_file)
    cases = freeze_cases(
        cfg,
        hellaswag_examples=args.hellaswag_examples,
        piqa_examples=args.piqa_examples,
        selection_namespace=args.selection_namespace,
        exclude_content_hashes_by_task=exclusions,
    )
    kwargs: dict[str, Any] = {
        "torch_dtype": args.dtype,
        "local_files_only": cfg.runtime.local_files_only,
        "cache_dir": os.environ.get("HF_HUB_CACHE"),
        "token": os.environ.get("HF_TOKEN"),
        "extra_model_kwargs": {
            "attn_implementation": cfg.runtime.attention_implementation
        },
    }
    source = load_pinned_checkpoint(
        _pin(cfg.source), device_map={"": args.source_device}, **kwargs
    )
    target = load_pinned_checkpoint(
        _pin(cfg.target), device_map={"": args.target_device}, **kwargs
    )
    source.model.eval().requires_grad_(False)
    target.model.eval().requires_grad_(False)
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]
    mapper = load_mapper_artifact(args.mapper, device=args.target_device, dtype=dtype)
    source_backend = HfGreedyBackend(
        source.model, torch=torch, device=args.source_device
    )
    target_backend = HfGreedyBackend(
        target.model, torch=torch, device=args.target_device
    )
    source_rope = QwenRotaryAdapter(source.model)
    target_rope = QwenRotaryAdapter(target.model)
    mapping_rope = _source_cache_rope_for_device(
        source_model=source.model,
        target_model=target.model,
        source_rope=source_rope,
        target_rope=target_rope,
        source_device=args.source_device,
        target_device=args.target_device,
    )
    rows: list[dict[str, Any]] = []
    for case in cases:
        prompt_ids, choices = case_tokenization(
            case, source.tokenizer, target.tokenizer
        )
        repair_suffix_tokens = effective_repair_suffix(
            prompt_tokens=len(prompt_ids),
            repair_suffix_tokens=args.repair_suffix_tokens,
            repair_suffix_fraction=args.repair_suffix_fraction,
        )
        source_ids = _tokenize(
            source.tokenizer,
            str(case["prompt"]),
            torch=torch,
            device=args.source_device,
        )
        target_ids = _tokenize(
            target.tokenizer,
            str(case["prompt"]),
            torch=torch,
            device=args.target_device,
        )
        if _token_ids(source_ids) != tuple(prompt_ids) or _token_ids(
            target_ids
        ) != tuple(prompt_ids):
            raise ValueError(f"{case['exact_id']}: runtime tokenizer parity failure")
        source_state = source_backend.prefill(source_ids[:, :-1])
        target_state = target_backend.prefill(target_ids[:, :-1])
        _, mapped_state, _ = _mapped_states(
            draft_backend=source_backend,
            target_backend=target_backend,
            draft_ids=source_ids,
            mapper=mapper,
            source_rope=mapping_rope,
            target_rope=target_rope,
            target_device=args.target_device,
            torch=torch,
            mapping_mode=args.mapping_mode,
            mapping_alpha=args.mapping_alpha,
            mapping_key_alpha=args.mapping_key_alpha,
            mapping_value_alpha=args.mapping_value_alpha,
            repair_suffix_tokens=repair_suffix_tokens,
        )
        scores = {
            "native_8b": score_choices(
                source.model,
                source_state,
                prompt_ids=prompt_ids,
                choice_ids=choices,
                torch=torch,
                device=args.source_device,
            ),
            "mapped_32b_fp8": score_choices(
                target.model,
                mapped_state,
                prompt_ids=prompt_ids,
                choice_ids=choices,
                torch=torch,
                device=args.target_device,
            ),
            "native_32b_fp8": score_choices(
                target.model,
                target_state,
                prompt_ids=prompt_ids,
                choice_ids=choices,
                torch=torch,
                device=args.target_device,
            ),
        }
        arms: dict[str, Any] = {}
        for arm in ARMS:
            prediction = max(range(len(scores[arm])), key=scores[arm].__getitem__)
            arms[arm] = {
                "choice_log_likelihoods": scores[arm],
                "prediction": prediction,
                "correct": prediction == case["label"],
            }
        rows.append(
            {
                "exact_id": case["exact_id"],
                "case_sha256": case["case_sha256"],
                "content_hash": case["content_hash"],
                "task": case["task"],
                "label": case["label"],
                "prompt_sha256": case["prompt_sha256"],
                "prompt_token_ids_sha256": token_ids_sha256(prompt_ids),
                "prompt_tokens": len(prompt_ids),
                "effective_repair_suffix_tokens": repair_suffix_tokens,
                "choice_token_ids_sha256": [token_ids_sha256(ids) for ids in choices],
                "arms": arms,
            }
        )
    payload = {
        "schema_version": SCHEMA,
        "config": {"path": str(args.config), "sha256": file_sha256(args.config)},
        "models": {
            "native_8b": cfg.source.to_dict(),
            "native_32b_fp8": cfg.target.to_dict(),
        },
        "arm_semantics": arm_semantics(cfg),
        "mapper": {
            "path": str(args.mapper),
            "sha256": file_sha256(args.mapper),
            "mode": args.mapping_mode,
            "mapping_alpha": args.mapping_alpha,
            "mapping_key_alpha": args.mapping_key_alpha,
            "mapping_value_alpha": args.mapping_value_alpha,
            "repair_suffix_tokens": args.repair_suffix_tokens,
            "repair_suffix_fraction": args.repair_suffix_fraction,
        },
        "datasets": {task: getattr(cfg.data, task).to_dict() for task in TASKS},
        "case_ids_sha256": stable_sha256([case["exact_id"] for case in cases]),
        "selection_namespace": args.selection_namespace,
        "cases_sha256": stable_sha256(cases),
        "case_count": len(cases),
        "rows": rows,
        "aggregate": aggregate(rows),
        "runtime": {
            "torch": torch.__version__,
            "transformers": _package_version("transformers"),
            "dtype": args.dtype,
            "source_device": args.source_device,
            "target_device": args.target_device,
        },
    }
    if exclusion_provenance is not None:
        payload["excluded_cases"] = exclusion_provenance
    atomic_write_json(args.output, payload)
    return payload


def validate_args(args: argparse.Namespace) -> None:
    if args.mapping_mode not in {"direct", "ridge", "blend"}:
        raise ValueError("mapping mode must be direct, ridge, or blend")
    for name in ("mapping_alpha", "mapping_key_alpha", "mapping_value_alpha"):
        value = getattr(args, name)
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between zero and one")
    if args.repair_suffix_tokens < 0:
        raise ValueError("repair_suffix_tokens must be non-negative")
    if (
        args.repair_suffix_fraction is not None
        and not 0.0 <= args.repair_suffix_fraction < 1.0
    ):
        raise ValueError("repair_suffix_fraction must be in [0, 1)")
    if args.dtype not in {"bfloat16", "float16", "float32"}:
        raise ValueError("unsupported dtype")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--exclude-cases-file",
        type=Path,
        default=None,
        help="prior quality artifact or case JSON whose task cases must be excluded",
    )
    parser.add_argument(
        "--mapping-mode", choices=("direct", "ridge", "blend"), default="ridge"
    )
    parser.add_argument("--mapping-alpha", type=float, default=0.5)
    parser.add_argument("--mapping-key-alpha", type=float, default=None)
    parser.add_argument("--mapping-value-alpha", type=float, default=None)
    parser.add_argument("--repair-suffix-tokens", type=int, default=0)
    parser.add_argument("--repair-suffix-fraction", type=float, default=None)
    parser.add_argument("--hellaswag-examples", type=int, default=None)
    parser.add_argument("--piqa-examples", type=int, default=None)
    parser.add_argument(
        "--selection-namespace",
        default="qwen3-8b-to-32b-fp8-full-choice",
    )
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = run(args)
    print(
        json.dumps(
            {
                "status": "complete",
                "case_count": payload["case_count"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
