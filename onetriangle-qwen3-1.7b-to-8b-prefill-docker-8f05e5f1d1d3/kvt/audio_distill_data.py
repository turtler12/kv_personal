"""Build audio-distillation data and capture pinned Qwen3-8B teacher outputs.

The module intentionally keeps dataset parsing permissive because VoiceBench exports have
used several column names over time.  Selection and emitted records are strict and stable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

MODEL_ID = "Qwen/Qwen3-8B"
MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
SCHEMA_VERSION = "audio-distill-v1"
DEFAULT_HELDOUT_CATEGORIES = ("law", "health")
_SPLITS = ("train", "val", "id_test", "ood_subject", "ood_task")


@dataclass(frozen=True)
class BuildConfig:
    roots: tuple[str, ...]
    output: str
    manifest: str
    seed: str = "audio-distill-v1"
    train_limit: int = 0
    val_limit: int = 0
    id_test_limit: int = 0
    ood_subject_limit: int = 0
    ood_task_limit: int = 0
    heldout_categories: tuple[str, ...] = DEFAULT_HELDOUT_CATEGORIES


@dataclass(frozen=True)
class TeacherConfig:
    input: str
    output: str
    shard_id: int = 0
    num_shards: int = 1
    top_k: int = 20
    max_new_tokens: int = 128
    device: str = "auto"
    dtype: str = "auto"
    flush_every: int = 16
    model_id: str = MODEL_ID
    revision: str = MODEL_REVISION


def canonical_text(value: Any) -> str:
    """Return stable single-spaced text for hashing and prompts."""
    if value is None:
        return ""
    return " ".join(str(value).strip().split())


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(canonical_text(prompt).encode("utf-8")).hexdigest()


def stable_key(seed: str, *parts: Any) -> str:
    body = "\x1f".join((seed, *(canonical_text(x) for x in parts)))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    atomic_write_text(path, "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows))


def _first(row: Mapping[str, Any], names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return default


def _choices(row: Mapping[str, Any]) -> list[str]:
    raw = _first(row, ("choices", "options", "answer_choices", "candidates"))
    if isinstance(raw, Mapping):
        return [canonical_text(raw[key]) for key in sorted(raw)]
    if isinstance(raw, (list, tuple)):
        return [canonical_text(x) for x in raw]
    values = [_first(row, (f"choice_{letter}", letter, letter.lower())) for letter in "ABCD"]
    return [canonical_text(x) for x in values if x is not None]


def _embedded_choices(prompt: str) -> list[str]:
    """Extract choices from VoiceBench prompts that already contain ``A. ...`` lines."""
    found: dict[str, str] = {}
    for line in str(prompt).splitlines():
        match = re.match(r"^\s*([A-Z])[.)]\s+(.+?)\s*$", line)
        if match:
            found[match.group(1)] = canonical_text(match.group(2))
    if len(found) < 2:
        return []
    letters = [chr(65 + index) for index in range(len(found))]
    return [found[letter] for letter in letters] if all(letter in found for letter in letters) else []


def normalize_mcq_answer(value: Any, choices: Sequence[str]) -> str:
    if isinstance(value, int) and 0 <= value < len(choices):
        return chr(65 + value)
    text = canonical_text(value)
    upper = text.upper()
    match = re.search(r"(?:^|\b)([A-Z])(?:\b|$)", upper)
    if match and ord(match.group(1)) - 65 < len(choices):
        return match.group(1)
    for index, choice in enumerate(choices):
        if text.casefold() == canonical_text(choice).casefold():
            return chr(65 + index)
    return text


def _format_mcq(question: str, choices: Sequence[str]) -> str:
    rendered = "\n".join(f"{chr(65 + index)}. {choice}" for index, choice in enumerate(choices))
    return f"{question}\n\n{rendered}\n\nGive a concise rationale, then end with `Answer: X`."


def row_to_record(domain: str, path: Path, row_index: int, row: Mapping[str, Any]) -> dict[str, Any]:
    raw_question = _first(row, ("question", "prompt", "query", "instruction"))
    question = canonical_text(raw_question)
    if not question:
        raise ValueError(f"missing question/prompt in {path}:{row_index}")
    choices = _choices(row)
    task_type = "mcq" if domain in {"openbookqa", "mmsu"} else "qa"
    prompt_has_choices = False
    if task_type == "mcq" and not choices:
        choices = _embedded_choices(str(raw_question))
        prompt_has_choices = bool(choices)
    if task_type == "mcq" and len(choices) < 2:
        raise ValueError(f"missing MCQ choices in {path}:{row_index}")
    answer = _first(row, ("answer", "label", "reference", "target", "output", "answerKey"))
    reference = normalize_mcq_answer(answer, choices) if task_type == "mcq" else canonical_text(answer)
    if not reference:
        raise ValueError(f"missing answer/reference in {path}:{row_index}")
    category = canonical_text(_first(row, ("category", "subject", "topic", "domain"), domain)).casefold()
    prompt = str(raw_question).strip() if prompt_has_choices else (
        _format_mcq(question, choices)
        if task_type == "mcq"
        else f"{question}\n\nAnswer directly and concisely."
    )
    source_path = str(path.resolve())
    record_id = stable_key(SCHEMA_VERSION, domain, source_path, row_index, prompt)[:24]
    return {
        "id": record_id,
        "domain": domain,
        "split": "",
        "prompt": prompt,
        "reference": reference,
        "task_type": task_type,
        "source_path": source_path,
        "source_row": row_index,
        "category": category,
    }


def discover_parquets(roots: Sequence[str]) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for root_text in roots:
        root = Path(root_text).expanduser().resolve()
        for domain in ("openbookqa", "mmsu", "sd-qa"):
            for path in sorted((root / domain).glob("*.parquet")):
                found.append((domain, path))
    if not found:
        raise FileNotFoundError("no parquet files found under openbookqa/, mmsu/, or sd-qa/")
    return found


def read_source_records(files: Sequence[tuple[str, Path]]) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - dependency error
        raise RuntimeError("build requires pyarrow") from exc
    records: list[dict[str, Any]] = []
    for domain, path in files:
        for index, row in enumerate(pq.read_table(path).to_pylist()):
            records.append(row_to_record(domain, path, index, row))
    return records


def _unique_by_prompt(rows: Iterable[dict[str, Any]], seed: str) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: stable_key(seed, prompt_hash(row["prompt"]), row["id"]))
    unique: dict[str, dict[str, Any]] = {}
    for row in ordered:
        unique.setdefault(prompt_hash(row["prompt"]), row)
    return list(unique.values())


def _take(rows: Sequence[dict[str, Any]], limit: int, split: str) -> list[dict[str, Any]]:
    if limit < 0:
        raise ValueError(f"{split} limit must be non-negative")
    count = len(rows) if limit == 0 else limit
    if len(rows) < count:
        raise ValueError(f"{split} requires {count} records but only {len(rows)} are available")
    return [{**row, "split": split} for row in rows[:count]]


def select_splits(records: Sequence[dict[str, Any]], config: BuildConfig) -> list[dict[str, Any]]:
    heldout = {canonical_text(x).casefold() for x in config.heldout_categories}
    actual_mmsu = {row["category"] for row in records if row["domain"] == "mmsu"}
    missing = heldout - actual_mmsu
    if missing:
        raise ValueError(f"held-out MMSU categories not found: {sorted(missing)}")

    id_pool = _unique_by_prompt(
        (row for row in records if row["domain"] == "openbookqa" or
         (row["domain"] == "mmsu" and row["category"] not in heldout)),
        config.seed + ":id",
    )
    val_n = config.val_limit
    test_n = config.id_test_limit
    train_n = len(id_pool) - val_n - test_n if config.train_limit == 0 else config.train_limit
    if train_n + val_n + test_n > len(id_pool):
        raise ValueError("requested train/val/id_test limits exceed unique in-distribution prompts")
    selected = _take(id_pool[:train_n], train_n, "train")
    selected += _take(id_pool[train_n:train_n + val_n], val_n, "val")
    selected += _take(id_pool[train_n + val_n:train_n + val_n + test_n], test_n, "id_test")

    ood_subject = _unique_by_prompt(
        (row for row in records if row["domain"] == "mmsu" and row["category"] in heldout),
        config.seed + ":ood_subject",
    )
    ood_task = _unique_by_prompt(
        (row for row in records if row["domain"] == "sd-qa"), config.seed + ":ood_task"
    )
    selected += _take(ood_subject, config.ood_subject_limit, "ood_subject")
    selected += _take(ood_task, config.ood_task_limit, "ood_task")

    train_hashes = {prompt_hash(row["prompt"]) for row in selected if row["split"] == "train"}
    eval_hashes = {prompt_hash(row["prompt"]) for row in selected if row["split"] != "train"}
    overlap = sorted(train_hashes & eval_hashes)
    if overlap:
        raise ValueError(f"prompt-hash overlap between train and evaluation splits: {overlap[:5]}")
    return sorted(selected, key=lambda row: (_SPLITS.index(row["split"]), stable_key(config.seed, row["id"])))


def build_dataset(config: BuildConfig) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    files = discover_parquets(config.roots)
    rows = select_splits(read_source_records(files), config)
    output = Path(config.output)
    manifest_path = Path(config.manifest)
    atomic_write_jsonl(output, rows)
    hashes = {split: sorted(prompt_hash(row["prompt"]) for row in rows if row["split"] == split) for split in _SPLITS}
    manifest = {
        "schema": SCHEMA_VERSION,
        "config": asdict(config),
        "selection_seed": config.seed,
        "counts": {split: sum(row["split"] == split for row in rows) for split in _SPLITS},
        "source_sha256s": {str(path.resolve()): file_sha256(path) for _domain, path in files},
        "prompt_hashes": hashes,
        "model_pins": {"teacher": {"model_id": MODEL_ID, "revision": MODEL_REVISION}},
    }
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return rows, manifest


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc


def shard_for(record_id: str, num_shards: int) -> int:
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    return int(hashlib.sha256(record_id.encode("utf-8")).hexdigest(), 16) % num_shards


def parse_prediction(text: str, task_type: str) -> str:
    clean = canonical_text(text)
    if task_type == "mcq":
        matches = re.findall(r"(?:answer\s*:\s*|\b)([A-Z])\b", clean, flags=re.IGNORECASE)
        return matches[-1].upper() if matches else ""
    return clean


def prediction_is_correct(prediction: str, reference: str, task_type: str) -> bool:
    if task_type == "mcq":
        return prediction.upper() == canonical_text(reference).upper()
    return canonical_text(prediction).casefold() == canonical_text(reference).casefold()


def teacher_instruction(record: Mapping[str, Any]) -> str:
    """Return the exact prompt later consumed by student training and evaluation."""
    return str(record["prompt"])


def capture_generated_tokens(model: Any, tokenizer: Any, prompt: str, *, max_new_tokens: int, top_k: int) -> dict[str, Any]:
    """Generate once and retain per-step top-k distributions from ``generate`` scores."""
    import torch

    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    encoded = tokenizer(rendered, return_tensors="pt")
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    input_length = encoded["input_ids"].shape[1]
    token_ids = generated.sequences[0, input_length:].tolist()
    per_token: list[dict[str, Any]] = []
    for token_id, scores in zip(token_ids, generated.scores, strict=True):
        logprobs = torch.log_softmax(scores[0].float(), dim=-1)
        values, ids = torch.topk(logprobs, min(top_k, logprobs.shape[-1]))
        per_token.append({
            "token_id": int(token_id),
            "topk_token_ids": [int(x) for x in ids.tolist()],
            "topk_logprobs": [float(x) for x in values.tolist()],
        })
    return {
        "teacher_text": tokenizer.decode(token_ids, skip_special_tokens=True).strip(),
        "teacher_token_ids": [int(x) for x in token_ids],
        "teacher_token_topk": per_token,
    }


def _local_snapshot(model_id: str, revision: str) -> Path | None:
    slug = "models--" + model_id.replace("/", "--")
    roots = [
        Path(os.environ.get("HF_HOME", "")).expanduser() if os.environ.get("HF_HOME") else None,
        Path.home() / ".cache" / "huggingface",
    ]
    for root in roots:
        if root is None:
            continue
        candidate = root / "hub" / slug / "snapshots" / revision
        if (candidate / "config.json").is_file():
            return candidate
    return None


def _load_teacher(config: TeacherConfig) -> tuple[Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - dependency error
        raise RuntimeError("teacher capture requires torch and transformers") from exc
    local_snapshot = _local_snapshot(config.model_id, config.revision)
    source = str(local_snapshot) if local_snapshot is not None else config.model_id
    pin_kwargs = {} if local_snapshot is not None else {"revision": config.revision}
    dtype = config.dtype if config.dtype == "auto" else getattr(torch, config.dtype)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, **pin_kwargs)
    kwargs: dict[str, Any] = {"local_files_only": True, "dtype": dtype, **pin_kwargs}
    if config.device == "auto":
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(source, **kwargs).eval()
    if config.device != "auto":
        model.to(config.device)
    return model, tokenizer


def capture_teacher(config: TeacherConfig, *, model: Any | None = None, tokenizer: Any | None = None) -> list[dict[str, Any]]:
    if not 0 <= config.shard_id < config.num_shards:
        raise ValueError("shard_id must satisfy 0 <= shard_id < num_shards")
    if config.top_k <= 0 or config.max_new_tokens <= 0 or config.flush_every <= 0:
        raise ValueError("top_k, max_new_tokens, and flush_every must be positive")
    input_rows = [row for row in iter_jsonl(Path(config.input)) if shard_for(row["id"], config.num_shards) == config.shard_id]
    output_path = Path(config.output)
    existing = list(iter_jsonl(output_path)) if output_path.exists() else []
    existing_by_id = {row["id"]: row for row in existing}
    if len(existing_by_id) != len(existing):
        raise ValueError("teacher output contains duplicate ids")
    if model is None or tokenizer is None:
        model, tokenizer = _load_teacher(config)
    pending = 0
    for record in input_rows:
        if record["id"] in existing_by_id:
            continue
        result = capture_generated_tokens(
            model, tokenizer, teacher_instruction(record), max_new_tokens=config.max_new_tokens, top_k=config.top_k
        )
        prediction = parse_prediction(result["teacher_text"], record["task_type"])
        enriched = {
            **record,
            **result,
            "teacher_prediction": prediction,
            "teacher_correct": prediction_is_correct(prediction, record["reference"], record["task_type"]),
            "teacher_model_id": config.model_id,
            "teacher_revision": config.revision,
            "teacher_shard_id": config.shard_id,
            "teacher_num_shards": config.num_shards,
        }
        existing.append(enriched)
        existing_by_id[record["id"]] = enriched
        pending += 1
        if pending >= config.flush_every:
            atomic_write_jsonl(output_path, existing)
            pending = 0
    if pending or not output_path.exists():
        atomic_write_jsonl(output_path, existing)
    return existing


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--root", action="append", required=True, dest="roots")
    build.add_argument("--output", required=True)
    build.add_argument("--manifest", required=True)
    build.add_argument("--seed", default="audio-distill-v1")
    for name in ("train", "val", "id-test", "ood-subject", "ood-task"):
        build.add_argument(f"--{name}-limit", type=int, default=0)
    build.add_argument("--heldout-category", action="append", dest="heldout_categories")

    teacher = sub.add_parser("teacher")
    teacher.add_argument("--input", required=True)
    teacher.add_argument("--output", required=True)
    teacher.add_argument("--shard-id", type=int, default=0)
    teacher.add_argument("--num-shards", type=int, default=1)
    teacher.add_argument("--top-k", type=int, default=20)
    teacher.add_argument("--max-new-tokens", type=int, default=128)
    teacher.add_argument("--device", default="auto")
    teacher.add_argument("--dtype", default="auto")
    teacher.add_argument("--flush-every", type=int, default=16)
    teacher.add_argument("--model-id", default=MODEL_ID)
    teacher.add_argument("--revision", default=MODEL_REVISION)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    values = vars(args)
    command = values.pop("command")
    if command == "build":
        values["roots"] = tuple(values["roots"])
        values["heldout_categories"] = tuple(values["heldout_categories"] or DEFAULT_HELDOUT_CATEGORIES)
        build_dataset(BuildConfig(**values))
    else:
        capture_teacher(TeacherConfig(**values))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
