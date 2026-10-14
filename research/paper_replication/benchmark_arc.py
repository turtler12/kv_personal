"""Paper-aligned ARC-Challenge proxy for a trained KV-Lingo translator.

This lane compares native Qwen3-1.7B prefill with mapped Qwen3-0.6B cache
transfer on all 1,172 official ARC-Challenge test questions.  The paper reports
Table 9 reference accuracies for this direction, but does not publish its exact
prompt, few-shot examples, or parser.  Consequently this is explicitly a
versioned zero-shot proxy, not an exact Table 9 replication.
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
import statistics
import sys
import time
from typing import Any, Iterable, Mapping, Sequence


DATASET_REPO = "allenai/ai2_arc"
DATASET_CONFIG = "ARC-Challenge"
DATASET_SPLIT = "test"
EXPECTED_ROWS = 1_172
PAPER_URL = "https://arxiv.org/abs/2609.32610v1"
PAPER_TARGET_ACCURACY = 0.770
PAPER_TARGET_SE = 0.012
PAPER_MAPPED_ACCURACY = 0.509
PAPER_MAPPED_SE = 0.012
PROMPT_VERSION = "arc-challenge-zero-shot-label-v1"
PROMPT_BUDGET = 3_072
DEFAULT_MAX_NEW_TOKENS = 1_024
DEFAULT_BOOTSTRAP_SAMPLES = 10_000
DEFAULT_SEED = 42
LABELS = ("A", "B", "C", "D")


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


def directory_identity(path: Path) -> dict[str, Any]:
    """Content-address a pinned local model snapshot for strict resume."""
    if not path.is_dir():
        raise ValueError(f"model path is not a pinned local directory: {path}")
    files = []
    for candidate in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = str(candidate.relative_to(path))
        metadata = file_metadata(candidate)
        files.append(
            {
                "path": relative,
                "bytes": metadata["bytes"],
                "sha256": metadata["sha256"],
            }
        )
    if not files:
        raise ValueError(f"model snapshot is empty: {path}")
    return {
        "resolved_path": str(path.resolve()),
        "files": files,
        "tree_sha256": sha256_bytes(canonical_json(files).encode()),
    }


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


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(canonical_json(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _choice_fields(row: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    choices = row.get("choices")
    if not isinstance(choices, Mapping):
        raise ValueError("ARC row lacks choices")
    labels, texts = choices.get("label"), choices.get("text")
    if not isinstance(labels, (list, tuple)) or not isinstance(texts, (list, tuple)):
        raise ValueError("ARC choices are malformed")
    labels, texts = [str(value).upper() for value in labels], [str(value) for value in texts]
    if len(labels) < 2 or len(labels) != len(texts) or len(set(labels)) != len(labels):
        raise ValueError("ARC choices require equal-length labels/text and distinct labels")
    if any(not label.strip() for label in labels):
        raise ValueError("ARC choice labels must be nonempty")
    return labels, texts


def normalize_gold(answer_key: Any, choice_labels: Sequence[str]) -> str:
    value = str(answer_key).strip().upper()
    if value in choice_labels:
        return value
    if value in {"1", "2", "3", "4"}:
        return choice_labels[int(value) - 1]
    raise ValueError(f"unsupported ARC answer key: {answer_key!r}")


def prepare_cases(
    rows: Iterable[Mapping[str, Any]],
    *,
    resolved_revision: str,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    target = EXPECTED_ROWS if limit is None else min(limit, EXPECTED_ROWS)
    selected, seen_ids, seen_content = [], set(), set()
    deviations = Counter()
    choice_count_distribution = Counter()
    source_rows_seen = 0
    for row_number, raw in enumerate(rows, 1):
        source_rows_seen += 1
        question = raw.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"ARC source row {row_number} has an invalid question")
        try:
            labels, choices = _choice_fields(raw)
            answer = normalize_gold(raw.get("answerKey"), labels)
        except ValueError as error:
            raise ValueError(f"ARC source row {row_number} is invalid: {error}") from error
        choice_count_distribution[str(len(labels))] += 1
        source_id = raw.get("id") or raw.get("_id")
        public = {"question": question, "labels": labels, "choices": choices}
        content_hash = sha256_bytes(canonical_json(public).encode())
        if not isinstance(source_id, (str, int)) or not str(source_id):
            source_id = "sha256:" + content_hash
            deviations["missing_id_used_hash"] += 1
        source_id = str(source_id)
        if source_id in seen_ids:
            raise ValueError(f"ARC source row {row_number} duplicates id {source_id!r}")
        if content_hash in seen_content:
            deviations["duplicate_content"] += 1
        seen_ids.add(source_id)
        seen_content.add(content_hash)
        if len(selected) == target:
            continue
        case_id = stable_hash("arc-case", resolved_revision, source_id)
        selected.append(
            {
                "id": case_id,
                "source_id": source_id,
                "source_revision": resolved_revision,
                "question": question,
                "choice_labels": labels,
                "choices": choices,
                "answer_label": answer,
                "content_sha256": content_hash,
                "case_sha256": stable_hash(case_id, content_hash, answer),
            }
        )
    if len(selected) != target:
        raise ValueError(f"requested {target} ARC-Challenge rows, found {len(selected)}")
    if limit is None and source_rows_seen != EXPECTED_ROWS:
        raise ValueError(
            f"official ARC-Challenge test census expected {EXPECTED_ROWS} rows, "
            f"found {source_rows_seen}"
        )
    return selected, {
        "scope": "smoke" if limit is not None else "full-arc-challenge-test",
        "limit": limit,
        "source_census": {
            "rows_seen": source_rows_seen,
            "unique_ids": len(seen_ids),
            "unique_content": len(seen_content),
            "choice_count_distribution": dict(sorted(choice_count_distribution.items())),
            "retained": len(selected),
        },
        "sampling_deviations": dict(sorted(deviations.items())),
    }


def prompt_message(case: Mapping[str, Any]) -> str:
    choices = "\n".join(
        f"{label}. {text}"
        for label, text in zip(case["choice_labels"], case["choices"], strict=True)
    )
    requested_labels = ", ".join(case["choice_labels"])
    return (
        "Answer the following multiple-choice question. Return only the answer label "
        f"from: {requested_labels}.\n\n"
        f"Question: {case['question']}\n\nChoices:\n{choices}\n\nAnswer:"
    )


def render_prompt_ids(tokenizer: Any, case: Mapping[str, Any]) -> list[int]:
    messages = [{"role": "user", "content": prompt_message(case)}]
    kwargs = {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_dict": False,
    }
    try:
        rendered = tokenizer.apply_chat_template(
            messages, enable_thinking=False, **kwargs
        )
    except TypeError as error:
        raise TypeError("Qwen tokenizer must support enable_thinking=False") from error
    if isinstance(rendered, Mapping):
        rendered = rendered["input_ids"]
    if rendered and isinstance(rendered[0], list):
        rendered = rendered[0]
    ids = [int(token) for token in rendered]
    if len(ids) < 2:
        raise ValueError("rendered ARC prompt needs at least two tokens")
    if len(ids) > PROMPT_BUDGET:
        raise ValueError(
            f"rendered ARC prompt has {len(ids)} tokens, exceeding the 3K={PROMPT_BUDGET} budget"
        )
    return ids


def parse_answer_label(text: str, choice_labels: Sequence[str] = LABELS) -> dict[str, Any]:
    """Lenient explicit parsing with fail-closed ambiguity reporting."""
    normalized_labels = [str(label).upper() for label in choice_labels]
    allowed = set(normalized_labels)
    if not normalized_labels or len(allowed) != len(normalized_labels):
        raise ValueError("choice labels must be nonempty and distinct")
    stripped = text.strip()
    candidates: list[str] = []

    label_pattern = "|".join(
        sorted((re.escape(label) for label in allowed), key=len, reverse=True)
    )

    def resolve(token: str) -> str | None:
        token = token.upper()
        if token.isdigit():
            position = int(token)
            return normalized_labels[position - 1] if 1 <= position <= len(normalized_labels) else None
        return token if token in allowed else None

    exact = re.fullmatch(
        rf"[\s\(\[]*({label_pattern}|\d+)[\s\)\]\.:,!]*",
        stripped,
        flags=re.IGNORECASE,
    )
    if exact:
        label = resolve(exact.group(1))
        if label is not None:
            candidates.append(label)

    explicit_patterns = (
        rf"\b(?:answer|choice|option)\s*(?:is|:)?\s*[\(\[]?({label_pattern}|\d+)[\)\]]?\b",
        rf"^\s*[\(\[]?({label_pattern}|\d+)[\)\]\.:]?(?:\s|$)",
    )
    for pattern in explicit_patterns:
        for match in re.finditer(pattern, stripped, flags=re.IGNORECASE):
            label = resolve(match.group(1))
            if label is not None:
                candidates.append(label)
    unique = sorted(set(candidates))
    if len(unique) == 1:
        return {"label": unique[0], "status": "parsed", "candidates": unique}
    if len(unique) > 1:
        return {"label": None, "status": "ambiguous", "candidates": unique}
    return {"label": None, "status": "unparsed", "candidates": []}


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower, upper = int(position), min(int(position) + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def paired_bootstrap_ci(
    mapped: Sequence[int], native: Sequence[int], *, samples: int, seed: int
) -> list[float] | None:
    if len(mapped) != len(native) or not mapped:
        raise ValueError("paired bootstrap requires equal nonempty inputs")
    if samples == 0:
        return None
    if samples < 0:
        raise ValueError("bootstrap samples must be nonnegative")
    differences = [left - right for left, right in zip(mapped, native, strict=True)]
    rng, count = random.Random(seed), len(differences)
    estimates = [
        sum(differences[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(samples)
    ]
    return [_percentile(estimates, 0.025), _percentile(estimates, 0.975)]


def score_predictions(
    rows: Sequence[Mapping[str, Any]], *, bootstrap_samples: int, bootstrap_seed: int
) -> dict[str, Any]:
    if not rows:
        raise ValueError("no ARC predictions to score")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("duplicate prediction IDs")
    correctness = {"native": [], "mapped": []}
    parse_status = {"native": Counter(), "mapped": Counter()}
    for row in rows:
        gold = row["answer_label"]
        for arm in ("native", "mapped"):
            parsed = row["parsed"][arm]
            parse_status[arm][parsed["status"]] += 1
            correctness[arm].append(int(parsed["label"] == gold))
    return {
        "count": len(rows),
        "accuracy": {
            arm: sum(values) / len(values) for arm, values in correctness.items()
        },
        "parse_status": {
            arm: dict(sorted(counts.items())) for arm, counts in parse_status.items()
        },
        "mapped_minus_native": (
            sum(correctness["mapped"]) - sum(correctness["native"])
        ) / len(rows),
        "mapped_minus_native_paired_bootstrap_95_ci": paired_bootstrap_ci(
            correctness["mapped"], correctness["native"],
            samples=bootstrap_samples, seed=bootstrap_seed,
        ),
        "bootstrap": {"samples": bootstrap_samples, "seed": bootstrap_seed},
    }


def item_standard_error(values: Sequence[float]) -> float:
    if len(values) < 2:
        raise ValueError("item standard error requires at least two evaluation items")
    return statistics.stdev(values) / len(values) ** 0.5


def _validated_correctness(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[int]]:
    correctness = {"native": [], "mapped": []}
    for row in rows:
        for arm in correctness:
            observed = int(row["parsed"][arm]["label"] == row["answer_label"])
            if int(row.get("correct", {}).get(arm, -1)) != observed:
                raise ValueError(f"prediction {row.get('id')} has inconsistent {arm} correctness")
            correctness[arm].append(observed)
    return correctness


def aggregate_runs(
    report_paths: Sequence[Path], *, bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    if len(report_paths) != 3:
        raise ValueError("aggregate requires exactly three complete run reports")
    runs = []
    for report_path in report_paths:
        report = json.loads(report_path.read_text())
        identity = report.get("identity")
        if not isinstance(identity, Mapping):
            raise ValueError(f"{report_path} lacks a run identity")
        if report.get("scope") != "full-arc-challenge-test" or report.get("case_count") != EXPECTED_ROWS:
            raise ValueError("aggregate refuses smoke or incomplete run reports")
        predictions_metadata = report.get("predictions")
        if not isinstance(predictions_metadata, Mapping) or not isinstance(
                predictions_metadata.get("path"), str):
            raise ValueError(f"{report_path} lacks prediction artifact metadata")
        predictions_path = Path(predictions_metadata["path"])
        observed_predictions = file_metadata(predictions_path)
        if any(observed_predictions.get(key) != predictions_metadata.get(key)
               for key in ("bytes", "sha256")):
            raise ValueError("aggregate prediction artifact differs from its run report")
        rows = read_jsonl(predictions_path)
        if len(rows) != EXPECTED_ROWS or len({row.get("id") for row in rows}) != EXPECTED_ROWS:
            raise ValueError("aggregate refuses smoke, incomplete, or duplicate prediction rows")
        protocol = identity.get("protocol", {})
        if (
            protocol.get("limit") is not None
            or protocol.get("prompt_version") != PROMPT_VERSION
            or protocol.get("prompt_budget") != PROMPT_BUDGET
            or protocol.get("max_new_tokens") != DEFAULT_MAX_NEW_TOKENS
            or protocol.get("decoding") != "greedy"
        ):
            raise ValueError("aggregate refuses smoke or non-paper prompt/decode protocol")
        training_seed = identity.get("checkpoint", {}).get("training_seed")
        if not isinstance(training_seed, int):
            raise ValueError("run identity lacks checkpoint training seed")
        if report.get("checkpoint_training_seed") != training_seed:
            raise ValueError("run report and identity checkpoint training seeds differ")
        runs.append({"predictions_path": predictions_path, "report_path": report_path,
                     "identity": identity, "rows": rows, "training_seed": training_seed,
                     "correctness": _validated_correctness(rows)})

    seeds = {run["training_seed"] for run in runs}
    if seeds != {42, 43, 44}:
        raise ValueError(f"aggregate requires distinct checkpoint training seeds 42/43/44, got {seeds}")
    checkpoint_hashes = {run["identity"]["checkpoint"].get("sha256") for run in runs}
    if None in checkpoint_hashes or len(checkpoint_hashes) != 3:
        raise ValueError("aggregate requires three distinct checkpoint artifacts")
    reference = runs[0]["identity"]
    reference_protocol = dict(reference["protocol"])
    reference_protocol.pop("evaluation_seed", None)
    for run in runs[1:]:
        identity = run["identity"]
        protocol = dict(identity["protocol"])
        protocol.pop("evaluation_seed", None)
        if identity.get("models") != reference.get("models"):
            raise ValueError("aggregate run model identities differ")
        if identity.get("data") != reference.get("data"):
            raise ValueError("aggregate run data identities differ")
        if identity.get("code") != reference.get("code"):
            raise ValueError("aggregate run benchmark/helper code identities differ")
        if protocol != reference_protocol:
            raise ValueError("aggregate run prompt/decode protocols differ")

    runs.sort(key=lambda item: item["training_seed"])
    reference_rows = runs[0]["rows"]
    reference_cases = {
        row["id"]: (row.get("case_sha256"), row["answer_label"]) for row in reference_rows
    }
    for run in runs[1:]:
        cases = {row["id"]: (row.get("case_sha256"), row["answer_label"])
                 for row in run["rows"]}
        if cases != reference_cases:
            raise ValueError("aggregate run case IDs, hashes, or gold labels differ")

    row_maps = [{row["id"]: row for row in run["rows"]} for run in runs]
    case_ids = [row["id"] for row in reference_rows]
    item_means: dict[str, list[float]] = {"native": [], "mapped": []}
    for case_id in case_ids:
        for arm in item_means:
            values = [int(row_map[case_id]["correct"][arm]) for row_map in row_maps]
            item_means[arm].append(sum(values) / len(values))

    arm_summary = {}
    for arm in ("native", "mapped"):
        seed_accuracy = {
            str(run["training_seed"]): sum(run["correctness"][arm]) / EXPECTED_ROWS
            for run in runs
        }
        accuracy_values = list(seed_accuracy.values())
        arm_summary[arm] = {
            "per_seed_accuracy": seed_accuracy,
            "seed_mean_accuracy": statistics.mean(accuracy_values),
            "seed_accuracy_sample_sd": statistics.stdev(accuracy_values),
            "item_mean_accuracy": statistics.mean(item_means[arm]),
            "item_standard_error": item_standard_error(item_means[arm]),
        }
    differences = [mapped - native for mapped, native in zip(
        item_means["mapped"], item_means["native"], strict=True)]
    return {
        "schema": "kvlingo-arc-challenge-three-seed-aggregate.v1",
        "classification": "paper-aligned proxy, not exact Table 9 replication",
        "training_seeds": [42, 43, 44],
        "case_count": EXPECTED_ROWS,
        "uncertainty_definition": (
            "average correctness for each evaluation item across seeds 42/43/44, then "
            "sample standard deviation across item means divided by sqrt(number of items)"
        ),
        "scores": arm_summary,
        "mapped_minus_native": {
            "item_mean": statistics.mean(differences),
            "item_standard_error": item_standard_error(differences),
            "paired_item_bootstrap_95_ci": paired_bootstrap_ci(
                item_means["mapped"], item_means["native"],
                samples=bootstrap_samples, seed=bootstrap_seed),
        },
        "paper_reference": {
            "native_target_mean": PAPER_TARGET_ACCURACY,
            "native_target_item_standard_error": PAPER_TARGET_SE,
            "mapped_mean": PAPER_MAPPED_ACCURACY,
            "mapped_item_standard_error": PAPER_MAPPED_SE,
        },
        "protocol": reference_protocol,
        "runs": [
            {"training_seed": run["training_seed"],
             "predictions": file_metadata(run["predictions_path"]),
             "report": file_metadata(run["report_path"]),
             "checkpoint": run["identity"]["checkpoint"]}
            for run in runs
        ],
        "deviations": [
            f"versioned zero-shot prompt {PROMPT_VERSION}; paper prompt/few-shot protocol unspecified",
            "conservative explicit-label parser; paper parser unspecified",
        ],
    }


def _load_core() -> Any:
    name = "paper_replication_kvlingo_core"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).with_name("kvlingo.py")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load KV-Lingo helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _model_step(model: Any, token: int, cache: Any, core: Any) -> tuple[Any, Any]:
    import torch

    device = next(model.parameters()).device
    position = torch.tensor([core.cache_sequence_length(cache)], device=device)
    output = model(
        input_ids=torch.tensor([[token]], device=device),
        past_key_values=cache,
        use_cache=True,
        cache_position=position,
        position_ids=position.unsqueeze(0),
        **core._logits_kwargs(model, 1),
    )
    return output.logits, output.past_key_values


def _decode(tokenizer: Any, ids: Sequence[int]) -> str:
    return str(tokenizer.decode(ids, skip_special_tokens=True))


def _greedy(
    model: Any, tokenizer: Any, first_logits: Any, cache: Any,
    *, max_new_tokens: int, core: Any,
) -> tuple[str, list[int]]:
    configured = model.generation_config.eos_token_id
    eos = {int(configured)} if isinstance(configured, int) else set(map(int, configured or []))
    logits, generated = first_logits, []
    for _ in range(max_new_tokens):
        token = int(logits[0, -1].argmax())
        generated.append(token)
        if token in eos:
            break
        logits, cache = _model_step(model, token, cache, core)
    return _decode(tokenizer, generated), generated


def generate_pair(
    case: Mapping[str, Any], source: Any, target: Any, tokenizer: Any,
    translator: Any, core: Any, *, max_new_tokens: int,
) -> dict[str, Any]:
    import torch

    ids = torch.tensor(render_prompt_ids(tokenizer, case), dtype=torch.long)
    cache_ids, boundary_id = ids[:-1], ids[-1:]
    with torch.inference_mode():
        source_pre, _ = core._prefix_capture(source, cache_ids)
        mapped_pre = translator(source_pre)
        mapped_pairs = core.target_cache_pairs(
            target, mapped_pre, cache_length=int(cache_ids.numel())
        )
        mapped_logits, mapped_cache = core.boundary_logits_with_cache(
            target,
            boundary_id,
            core.dynamic_cache(mapped_pairs, target.config),
            cache_length=int(cache_ids.numel()),
        )
        device = next(target.parameters()).device
        native_output = target(
            input_ids=ids.unsqueeze(0).to(device),
            use_cache=True,
            **core._logits_kwargs(target, 1),
        )
        mapped_text, mapped_ids = _greedy(
            target, tokenizer, mapped_logits, mapped_cache,
            max_new_tokens=max_new_tokens, core=core,
        )
        native_text, native_ids = _greedy(
            target, tokenizer, native_output.logits, native_output.past_key_values,
            max_new_tokens=max_new_tokens, core=core,
        )
    return {
        "outputs": {"native": native_text, "mapped": mapped_text},
        "generated_token_ids": {"native": native_ids, "mapped": mapped_ids},
        "parsed": {
            "native": parse_answer_label(native_text, case["choice_labels"]),
            "mapped": parse_answer_label(mapped_text, case["choice_labels"]),
        },
        "prompt_tokens": int(ids.numel()),
        "prefill_contract": {
            "native_target_context_tokens": int(ids.numel()),
            "mapped_source_context_tokens": int(cache_ids.numel()),
            "mapped_target_context_prefill_tokens": 0,
            "mapped_target_boundary_tokens": 1,
        },
    }


def _prepare(args: argparse.Namespace) -> None:
    from datasets import load_dataset  # type: ignore[import-not-found]
    from huggingface_hub import HfApi, hf_hub_download

    if args.output.exists() or args.manifest.exists():
        raise ValueError("refusing to overwrite ARC cases or manifest")
    api = HfApi()
    info = api.dataset_info(DATASET_REPO, revision=args.revision, files_metadata=True)
    resolved_revision = str(info.sha)
    parquet_files = [
        sibling.rfilename
        for sibling in info.siblings or []
        if DATASET_CONFIG.lower() in sibling.rfilename.lower()
        and DATASET_SPLIT in sibling.rfilename.lower()
        and sibling.rfilename.endswith(".parquet")
    ]
    source_files = []
    for sibling in info.siblings or []:
        if sibling.rfilename not in parquet_files:
            continue
        lfs = getattr(sibling, "lfs", None)
        source_files.append(
            {
                "path": sibling.rfilename,
                "blob_id": getattr(sibling, "blob_id", None),
                "size": getattr(sibling, "size", None),
                "lfs_sha256": (
                    lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
                ),
            }
        )
    if parquet_files:
        local_files = [
            hf_hub_download(
                DATASET_REPO, filename, repo_type="dataset",
                revision=resolved_revision, cache_dir=args.cache_dir,
            )
            for filename in parquet_files
        ]
        stream = load_dataset(
            "parquet", data_files={DATASET_SPLIT: local_files},
            split=DATASET_SPLIT, streaming=True,
        )
        loader = "resolved direct parquet"
    else:
        stream = load_dataset(
            DATASET_REPO, DATASET_CONFIG, split=DATASET_SPLIT,
            revision=resolved_revision, streaming=True, cache_dir=args.cache_dir,
        )
        loader = "datasets config fallback; resolved repo exposed no direct parquet"
    cases, audit = prepare_cases(
        stream, resolved_revision=resolved_revision, limit=args.limit
    )
    write_jsonl(args.output, cases)
    manifest = {
        "schema": "kvlingo-arc-challenge-cases.v1",
        "source": {
            "repo": DATASET_REPO,
            "config": DATASET_CONFIG,
            "split": DATASET_SPLIT,
            "requested_revision": args.revision,
            "resolved_revision": resolved_revision,
            "files": source_files,
            "loader": loader,
        },
        "artifact": {
            **file_metadata(args.output),
            "row_ids_sha256": sha256_bytes(
                canonical_json([case["id"] for case in cases]).encode()
            ),
        },
        "protocol": {
            "name": PROMPT_VERSION,
            "prompt_budget_tokens": PROMPT_BUDGET,
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            "decoding": "greedy",
            "zero_shot": True,
            "request": "answer label only",
            "native_chat_template": "Qwen apply_chat_template(enable_thinking=False)",
        },
        "scope": audit["scope"],
        "limit": args.limit,
        "source_census": audit["source_census"],
        "sampling_deviations": audit["sampling_deviations"],
        "paper_alignment": {
            "paper": PAPER_URL,
            "direction": "Qwen3-0.6B -> Qwen3-1.7B",
            "table": 9,
            "reference": {
                "native_target_accuracy": PAPER_TARGET_ACCURACY,
                "native_target_standard_error": PAPER_TARGET_SE,
                "mapped_accuracy_mean": PAPER_MAPPED_ACCURACY,
                "mapped_accuracy_standard_error": PAPER_MAPPED_SE,
            },
            "classification": "paper-aligned proxy",
            "deviations": [
                "paper prompt and few-shot protocol are unspecified; this lane freezes a versioned zero-shot prompt",
                "paper answer parser is unspecified; this lane freezes a conservative explicit-label parser",
                "single checkpoint/seed result; paper reference averages seeds 42/43/44 and reports item standard error",
            ],
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _run_identity(args: argparse.Namespace, manifest: Mapping[str, Any],
                  checkpoint_training_seed: int) -> dict[str, Any]:
    return {
        "schema": "kvlingo-arc-run-identity.v1",
        "code": {
            "benchmark_arc_sha256": file_metadata(Path(__file__))["sha256"],
            "kvlingo_helpers_sha256": file_metadata(Path(__file__).with_name("kvlingo.py"))["sha256"],
        },
        "models": {
            "source": directory_identity(Path(args.source_model)),
            "target": directory_identity(Path(args.target_model)),
        },
        "data": {
            "cases": file_metadata(args.cases),
            "manifest_sha256": file_metadata(args.manifest)["sha256"],
            "resolved_revision": manifest["source"]["resolved_revision"],
        },
        "checkpoint": {**file_metadata(args.checkpoint),
                       "training_seed": checkpoint_training_seed},
        "protocol": {
            "prompt_version": PROMPT_VERSION,
            "prompt_budget": PROMPT_BUDGET,
            "max_new_tokens": args.max_new_tokens,
            "limit": args.limit,
            "attention_backend": args.attention_backend,
            "evaluation_seed": args.seed,
            "decoding": "greedy",
        },
    }


def _run(args: argparse.Namespace) -> None:
    manifest = json.loads(args.manifest.read_text())
    cases_metadata = file_metadata(args.cases)
    if any(
        cases_metadata[key] != manifest["artifact"][key]
        for key in ("bytes", "sha256")
    ):
        raise ValueError("ARC cases differ from pinned manifest")
    cases = read_jsonl(args.cases)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        cases = cases[: args.limit]
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")

    core = _load_core()
    model_args = argparse.Namespace(
        source_model=args.source_model,
        target_model=args.target_model,
        device=args.device,
        attention_backend=args.attention_backend,
    )
    source, target, tokenizer = core._load_models(model_args)
    translator, checkpoint_payload = core.load_translator(
        args.checkpoint, next(target.parameters()).device
    )
    translator.eval()
    if checkpoint_payload.get("stage") != "stage2":
        raise ValueError("ARC benchmark requires a stage-2 translator checkpoint")
    expected_translator = core._new_translator(
        source, target, next(target.parameters()).device
    )
    if any(
        getattr(translator, field) != getattr(expected_translator, field)
        for field in ("layers", "source_width", "target_width")
    ):
        raise ValueError("translator checkpoint geometry differs from loaded models")
    checkpoint_metadata = checkpoint_payload.get("metadata", {})
    checkpoint_training_seed = checkpoint_metadata.get("seed")
    if not isinstance(checkpoint_training_seed, int):
        raise ValueError("translator checkpoint lacks an integer training seed")
    for field, actual in (
        ("source_model", args.source_model),
        ("target_model", args.target_model),
    ):
        pinned = checkpoint_metadata.get(field)
        if pinned is not None and Path(pinned).resolve() != Path(actual).resolve():
            raise ValueError(f"translator checkpoint {field} differs from benchmark model")

    identity = _run_identity(args, manifest, checkpoint_training_seed)
    metadata_path = args.output.with_suffix(args.output.suffix + ".metadata.json")
    expected = {case["id"]: case["case_sha256"] for case in cases}
    completed: dict[str, dict[str, Any]] = {}
    if args.output.exists():
        if not args.resume:
            raise ValueError(f"refusing to overwrite {args.output}")
        if not metadata_path.exists() or json.loads(metadata_path.read_text()).get("identity") != identity:
            raise ValueError("strict resume identity differs from existing ARC run")
        for row in read_jsonl(args.output):
            if expected.get(row.get("id")) != row.get("case_sha256"):
                raise ValueError("resumed ARC row differs from frozen case")
            completed[str(row["id"])] = row
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(
            json.dumps({"identity": identity}, indent=2, sort_keys=True) + "\n"
        )

    for index, case in enumerate(cases, 1):
        if case["id"] in completed:
            continue
        started = time.perf_counter()
        result = generate_pair(
            case, source, target, tokenizer, translator, core,
            max_new_tokens=args.max_new_tokens,
        )
        row = {
            "id": case["id"],
            "case_sha256": case["case_sha256"],
            "answer_label": case["answer_label"],
            **result,
            "correct": {
                arm: int(result["parsed"][arm]["label"] == case["answer_label"])
                for arm in ("native", "mapped")
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
        append_jsonl(args.output, row)
        completed[str(case["id"])] = row
        print(f"[benchmark-arc] {index}/{len(cases)} {case['id'][:12]}", flush=True)

    ordered = [completed[str(case["id"])] for case in cases]
    deviations = [
        f"versioned zero-shot prompt {PROMPT_VERSION}; paper prompt/few-shot protocol unspecified",
        "conservative explicit-label parser; paper parser unspecified",
        "single local checkpoint rather than paper's three-seed aggregate",
    ]
    if args.max_new_tokens != DEFAULT_MAX_NEW_TOKENS:
        deviations.append(
            f"max_new_tokens={args.max_new_tokens} differs from paper cap={DEFAULT_MAX_NEW_TOKENS}"
        )
    report = {
        "schema": "kvlingo-arc-challenge-report.v1",
        "classification": "paper-aligned proxy, not exact Table 9 replication",
        "identity": identity,
        "scope": "smoke" if args.limit is not None else manifest["scope"],
        "reference": {
            "paper_table": 9,
            "native_target_accuracy": PAPER_TARGET_ACCURACY,
            "native_target_standard_error": PAPER_TARGET_SE,
            "mapped_accuracy_mean": PAPER_MAPPED_ACCURACY,
            "mapped_accuracy_standard_error": PAPER_MAPPED_SE,
        },
        "generation": {
            "decoding": "greedy",
            "max_new_tokens": args.max_new_tokens,
            "paper_max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            "paper_matched": args.max_new_tokens == DEFAULT_MAX_NEW_TOKENS,
        },
        "checkpoint_training_seed": checkpoint_training_seed,
        "deviations": deviations,
        "scores": score_predictions(
            ordered,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        ),
        "ambiguities": [
            {
                "id": row["id"],
                "arm": arm,
                "status": row["parsed"][arm]["status"],
                "candidates": row["parsed"][arm]["candidates"],
            }
            for row in ordered
            for arm in ("native", "mapped")
            if row["parsed"][arm]["status"] != "parsed"
        ],
        "predictions": file_metadata(args.output),
        "case_count": len(ordered),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def _aggregate(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise ValueError(f"refusing to overwrite {args.output}")
    result = aggregate_runs(
        args.reports, bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="freeze official ARC-Challenge test")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--revision", default="main")
    prepare.add_argument("--cache-dir")
    prepare.add_argument(
        "--limit", type=int,
        help="SMOKE ONLY: freeze at most this many of the official 1,172 rows",
    )
    prepare.set_defaults(func=_prepare)

    run = subparsers.add_parser("run", help="run paired native/mapped ARC generations")
    run.add_argument("--cases", type=Path, required=True)
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--source-model", required=True)
    run.add_argument("--target-model", required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--report", type=Path, required=True)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--attention-backend", choices=("sdpa", "eager"), default="sdpa")
    run.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    run.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    run.add_argument("--bootstrap-seed", type=int, default=DEFAULT_SEED)
    run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run.add_argument(
        "--limit", type=int,
        help="SMOKE ONLY: run at most this many frozen questions",
    )
    run.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    run.set_defaults(func=_run)

    aggregate = subparsers.add_parser(
        "aggregate", help="strictly aggregate complete ARC predictions for seeds 42/43/44")
    aggregate.add_argument("--reports", type=Path, nargs=3, required=True,
                           metavar=("REPORT42", "REPORT43", "REPORT44"))
    aggregate.add_argument("--output", type=Path, required=True)
    aggregate.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    aggregate.add_argument("--bootstrap-seed", type=int, default=DEFAULT_SEED)
    aggregate.set_defaults(func=_aggregate)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
