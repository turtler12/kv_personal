"""Evaluate Qwen3-1.7B audio-data distillation adapters.

The input is the merged teacher-capture JSONL.  The reader intentionally accepts
both the campaign's canonical fields and common aliases so captures can be
inspected or re-scored without rewriting them.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import string
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

MODEL_NAME = "1.7B"
MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
_ARTICLES = {"a", "an", "the"}
_EXPLICIT_ANSWER_RE = re.compile(
    r"(?i)(?:correct\s+)?answer\s*(?:is\s*)?:?\s*(?:\*\*)?\s*[\[(]?([A-Z])(?=[\]).:*\s]|$)"
)
_OPTION_RE = re.compile(
    r"(?i)\boption\s*(?:is\s*)?:?\s*(?:\*\*)?\s*[\[(]?([A-Z])(?=[\]).:*\s]|$)"
)
_LEADING_LETTER_RE = re.compile(
    r"(?i)^\s*(?:\*\*)?\s*[\[(]?([A-Z])(?=[\]).:*\s]|$)"
)
_FINAL_LETTER_RE = re.compile(
    r"(?i)(?<![A-Z])[\[(]?([A-Z])[\])]?\s*[.,:;*]*\s*$"
)


def _local_snapshot(model_id: str, revision: str) -> Path | None:
    """Resolve a pinned Hugging Face snapshot without contacting the Hub."""
    cache_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    snapshot = cache_root / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots" / revision
    return snapshot if snapshot.is_dir() else None


def _first(row: Mapping[str, Any], names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        value = row.get(name)
        if value is not None and value != "":
            return value
    return default


def _nested_first(row: Mapping[str, Any], names: Sequence[str], default: Any = None) -> Any:
    value = _first(row, names)
    if value is not None:
        return value
    for parent in ("example", "item", "data", "metadata", "teacher"):
        child = row.get(parent)
        if isinstance(child, Mapping):
            value = _first(child, names)
            if value is not None:
                return value
    return default


def normalize_answer(value: Any) -> str:
    text = str(value or "").lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(token for token in text.split() if token not in _ARTICLES)


def token_f1(prediction: Any, reference: Any) -> float:
    pred = normalize_answer(prediction).split()
    gold = normalize_answer(reference).split()
    if not pred or not gold:
        return float(pred == gold)
    common = collections.Counter(pred) & collections.Counter(gold)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def _choices(row: Mapping[str, Any]) -> list[str]:
    raw = _nested_first(row, ("choices", "options", "candidates"), [])
    if isinstance(raw, Mapping):
        return [str(v) for _, v in sorted(raw.items(), key=lambda pair: str(pair[0]))]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        result = []
        for choice in raw:
            if isinstance(choice, Mapping):
                result.append(str(_first(choice, ("text", "value", "label", "content"), "")))
            else:
                result.append(str(choice))
        return result
    return []


def extract_mcq(value: Any, choices: Sequence[str]) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    max_index = len(choices) - 1 if choices else 3

    def valid(letter: str) -> str | None:
        upper = letter.upper()
        return upper if 0 <= ord(upper) - ord("A") <= max_index else None

    for pattern in (_EXPLICIT_ANSWER_RE, _OPTION_RE):
        matches = list(pattern.finditer(text))
        if matches:
            answer = valid(matches[-1].group(1))
            if answer is not None:
                return answer
    leading = _LEADING_LETTER_RE.search(text)
    if leading:
        answer = valid(leading.group(1))
        if answer is not None:
            return answer
    final = _FINAL_LETTER_RE.search(text)
    if final:
        answer = valid(final.group(1))
        if answer is not None:
            return answer
    norm = normalize_answer(text)
    hits = [i for i, choice in enumerate(choices) if normalize_answer(choice) == norm]
    if len(hits) == 1:
        return chr(ord("A") + hits[0])
    # Permit an answer containing the exact option text, but only when unique.
    contained = [i for i, choice in enumerate(choices) if normalize_answer(choice) and normalize_answer(choice) in norm]
    if len(contained) == 1:
        return chr(ord("A") + contained[0])
    return None


def _gold(row: Mapping[str, Any]) -> Any:
    value = _nested_first(row, ("gold", "answer", "target", "reference", "label", "correct_answer"))
    if isinstance(value, Mapping):
        return _first(value, ("text", "answer", "label", "value"), "")
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return value[0] if value else ""
    return value


def _teacher_text(row: Mapping[str, Any]) -> str:
    value = _nested_first(
        row,
        ("teacher_text", "teacher_response", "teacher_output", "teacher_answer", "response", "completion", "output",
         "generated_text"),
        "",
    )
    if isinstance(value, Mapping):
        value = _first(value, ("text", "content", "answer", "completion"), "")
    return str(value or "")


def _task(row: Mapping[str, Any], choices: Sequence[str]) -> str:
    declared = str(_nested_first(row, ("task_type", "task", "kind", "format"), "")).lower()
    if choices or any(key in declared for key in ("mcq", "multiple", "choice")):
        return "mcq"
    return "qa"


def _messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    raw = _nested_first(row, ("messages", "conversation", "chat"))
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        messages = []
        for message in raw:
            if isinstance(message, Mapping):
                role = str(_first(message, ("role", "speaker"), "user"))
                content = str(_first(message, ("content", "text", "value"), ""))
                if content:
                    messages.append({"role": role, "content": content})
        if messages:
            return messages
    prompt = _nested_first(row, ("prompt", "input", "question", "instruction", "query"), "")
    context = _nested_first(row, ("context", "passage", "transcript", "audio_transcript"), "")
    choices = _choices(row)
    parts = []
    if context:
        parts.append(f"Context:\n{context}")
    parts.append(str(prompt))
    if choices:
        parts.append("\n".join(f"{chr(65 + i)}. {choice}" for i, choice in enumerate(choices)))
        parts.append("Answer with the option letter only.")
    return [{"role": "user", "content": "\n\n".join(part for part in parts if part)}]


def _load_rows(paths: Sequence[Path], splits: set[str], limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open() as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_no}: expected a JSON object")
                split = str(_nested_first(row, ("split", "eval_split", "partition"), "unspecified"))
                if splits and split not in splits:
                    continue
                row.setdefault("_source_file", str(path))
                row.setdefault("_source_line", line_no)
                rows.append(row)
                if limit is not None and len(rows) >= limit:
                    return rows
    return rows


def _apply_adapter(model: Any, adapter_dir: Path) -> Any:
    """Use the trainer's manual adapter loader and saved safetensors metadata."""
    from . import audio_distill_train as trainer
    from safetensors import safe_open

    path = adapter_dir / "adapter.safetensors" if adapter_dir.is_dir() else adapter_dir
    if not path.is_file():
        raise FileNotFoundError(f"adapter weights not found: {path}")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    try:
        rank, alpha = int(metadata["rank"]), float(metadata["alpha"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"adapter metadata in {path} must contain numeric rank and alpha") from exc
    utility = getattr(trainer, "load_adapter", None)
    if utility is None:
        raise RuntimeError("kvt.audio_distill_train.load_adapter is unavailable")
    result = utility(model, path, rank=rank, alpha=alpha, dropout=0.0)
    return model if result is None else result


def _set_adapter_enabled(model: Any, enabled: bool) -> None:
    """Enable LoRA updates only for task families covered by adapter training."""
    for module in model.modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B") and hasattr(module, "scaling"):
            if not hasattr(module, "_audio_distill_scaling"):
                module._audio_distill_scaling = float(module.scaling)
            module.scaling = module._audio_distill_scaling if enabled else 0.0


def _bootstrap(values: Sequence[float], samples: int, seed: int) -> dict[str, float | None]:
    if not values:
        return {"low": None, "high": None}
    if len(values) == 1 or samples <= 0:
        return {"low": float(values[0]), "high": float(values[0])}
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return {"low": means[int(0.025 * (samples - 1))], "high": means[int(0.975 * (samples - 1))]}


def _mean(values: Iterable[float]) -> float | None:
    seq = list(values)
    return sum(seq) / len(seq) if seq else None


def _metrics(items: Sequence[Mapping[str, Any]], bootstrap_samples: int, seed: int) -> dict[str, Any]:
    def vals(key: str, task: str | None = None) -> list[float]:
        return [float(item[key]) for item in items if key in item and (task is None or item["task_type"] == task)]

    mcq_acc = vals("correct", "mcq")
    qa_em, qa_f1 = vals("exact_match", "qa"), vals("token_f1", "qa")
    agreement = vals("teacher_agreement")
    invalid = vals("invalid")
    result: dict[str, Any] = {
        "n": len(items),
        "mcq_n": len(mcq_acc),
        "mcq_accuracy": _mean(mcq_acc),
        "qa_n": len(qa_em),
        "qa_exact_match": _mean(qa_em),
        "qa_token_f1": _mean(qa_f1),
        "teacher_agreement": _mean(agreement),
        "invalid_rate": _mean(invalid),
    }
    for name, series in (("mcq_accuracy", mcq_acc), ("qa_exact_match", qa_em), ("qa_token_f1", qa_f1),
                         ("teacher_agreement", agreement), ("invalid_rate", invalid)):
        result[f"{name}_ci95"] = _bootstrap(series, bootstrap_samples, seed + sum(map(ord, name)))
    return result


def _generate(model: Any, tokenizer: Any, row: Mapping[str, Any], device: str, max_new_tokens: int) -> str:
    import torch

    prompt = tokenizer.apply_chat_template(
        _messages(row), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True).strip()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-jsonl", type=Path, action="append", required=True,
                        help="Merged teacher capture JSONL; repeat for multiple files")
    parser.add_argument("--adapter-dir", type=Path, help="Trainer output directory; omit for the base-model arm")
    parser.add_argument(
        "--adapter-task-gate",
        choices=("all", "mcq"),
        default="all",
        help="apply the adapter to every row or only to MCQ rows, preserving base behavior on unseen QA tasks",
    )
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--split", action="append", default=[], help="Split to evaluate; repeatable")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--mcq-max-new-tokens",
        type=int,
        help="optional shorter generation limit for MCQ rows; QA rows use --max-new-tokens",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261027)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.limit is not None and args.limit < 0:
        raise SystemExit("--limit must be non-negative")
    if args.max_new_tokens <= 0:
        raise SystemExit("--max-new-tokens must be positive")
    if args.mcq_max_new_tokens is not None and args.mcq_max_new_tokens <= 0:
        raise SystemExit("--mcq-max-new-tokens must be positive")
    rows = _load_rows(args.teacher_jsonl, set(args.split), args.limit)
    if not rows:
        raise SystemExit("no rows matched the requested input and splits")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, args.dtype)
    local_snapshot = _local_snapshot(MODEL_ID, MODEL_REVISION)
    source: str | Path = local_snapshot or MODEL_ID
    pin_kwargs = {} if local_snapshot else {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(
        source,
        **pin_kwargs,
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        source,
        **pin_kwargs,
        local_files_only=True,
        trust_remote_code=False,
        dtype=dtype,
        attn_implementation="sdpa",
    ).to(args.device).eval()
    if args.adapter_dir:
        model = _apply_adapter(model, args.adapter_dir)
        model.eval()

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    scored: list[dict[str, Any]] = []
    with args.output_jsonl.open("w") as output:
        for index, row in enumerate(rows):
            choices = _choices(row)
            task = _task(row, choices)
            if args.adapter_dir:
                _set_adapter_enabled(model, args.adapter_task_gate == "all" or task == "mcq")
            gold, teacher = _gold(row), _teacher_text(row)
            teacher_answer = str(_nested_first(row, ("teacher_prediction",), teacher))
            generation_limit = (
                args.mcq_max_new_tokens
                if task == "mcq" and args.mcq_max_new_tokens is not None
                else args.max_new_tokens
            )
            prediction = _generate(model, tokenizer, row, args.device, generation_limit)
            item: dict[str, Any] = {
                "index": index,
                "id": str(_nested_first(row, ("id", "example_id", "uid", "key"), index)),
                "split": str(_nested_first(row, ("split", "eval_split", "partition"), "unspecified")),
                "domain": str(_nested_first(row, ("domain", "dataset", "source", "benchmark"), "unspecified")),
                "task_type": task,
                "prediction": prediction,
                "teacher_response": teacher,
                "gold": gold,
                "invalid": 0.0,
            }
            if task == "mcq":
                pred_choice = extract_mcq(prediction, choices)
                gold_choice = extract_mcq(gold, choices)
                teacher_choice = extract_mcq(teacher, choices) or extract_mcq(teacher_answer, choices)
                item.update(predicted_choice=pred_choice, gold_choice=gold_choice, teacher_choice=teacher_choice)
                item["invalid"] = float(pred_choice is None)
                item["correct"] = float(pred_choice is not None and gold_choice is not None and pred_choice == gold_choice)
                if teacher_choice is not None:
                    item["teacher_agreement"] = float(pred_choice is not None and pred_choice == teacher_choice)
            else:
                item["invalid"] = float(not normalize_answer(prediction))
                item["exact_match"] = float(normalize_answer(prediction) == normalize_answer(gold))
                item["token_f1"] = token_f1(prediction, gold)
                if normalize_answer(teacher_answer):
                    item["teacher_agreement"] = token_f1(prediction, teacher_answer)
            scored.append(item)
            output.write(json.dumps(item, ensure_ascii=False) + "\n")
            output.flush()

    groups: dict[str, Any] = {}
    for field in ("split", "domain"):
        grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for item in scored:
            grouped[str(item[field])].append(item)
        groups[f"per_{field}"] = {
            name: _metrics(items, args.bootstrap_samples, args.seed) for name, items in sorted(grouped.items())
        }
    summary = {
        "model": {"name": MODEL_NAME, "model_id": MODEL_ID, "revision": MODEL_REVISION},
        "mode": "adapter" if args.adapter_dir else "base",
        "adapter_task_gate": args.adapter_task_gate if args.adapter_dir else None,
        "adapter_dir": str(args.adapter_dir.resolve()) if args.adapter_dir else None,
        "teacher_jsonl": [str(path.resolve()) for path in args.teacher_jsonl],
        "requested_splits": args.split,
        "limit": args.limit,
        "generation": {
            "do_sample": False,
            "enable_thinking": False,
            "max_new_tokens": args.max_new_tokens,
            "mcq_max_new_tokens": args.mcq_max_new_tokens,
        },
        "overall": _metrics(scored, args.bootstrap_samples, args.seed),
        **groups,
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
