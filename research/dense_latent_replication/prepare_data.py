"""Prepare pinned public datasets for Dense Latent Communication replication.

Requires ``datasets==4.4.1`` and ``huggingface_hub`` at execution time.  Imports
are lazy so the row transforms remain usable in lightweight test environments.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Iterable, Mapping, Sequence

if __package__:
    from .data import (
        canonical_json,
        canonicalize_arc_question,
        extract_final_answer,
        normalize_question,
        render_openhermes,
        sha256_text,
        stable_row_id,
        SYMBOLIC_EQUIVALENCE_POLICY,
    )
else:  # Support direct CLI execution without importing the torch-heavy package.
    from data import (  # type: ignore
        canonical_json,
        canonicalize_arc_question,
        extract_final_answer,
        normalize_question,
        render_openhermes,
        sha256_text,
        stable_row_id,
        SYMBOLIC_EQUIVALENCE_POLICY,
    )


DATASETS_VERSION = "4.4.1"
SOURCES: dict[str, tuple[str, str | None]] = {
    "openhermes": ("teknium/OpenHermes-2.5", None),
    "gsm8k": ("openai/gsm8k", "main"),
    "math_algebra": ("EleutherAI/hendrycks_math", "algebra"),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge"),
    "math500": ("HuggingFaceH4/MATH-500", None),
    "openbookqa": ("allenai/openbookqa", "main"),
    "mmlu_redux": ("edinburgh-dawg/mmlu-redux-2.0", None),
    "medqa": ("GBaker/MedQA-USMLE-4-options-hf", "default"),
}
CORE_SOURCE_NAMES = (
    "openhermes",
    "gsm8k",
    "math_algebra",
    "arc_challenge",
    "math500",
    "openbookqa",
)
OOD_SOURCE_NAMES = ("mmlu_redux", "medqa")
MMLU_REDUX_EXPECTED_CONFIGS = 57
MMLU_REDUX_EXPECTED_ROWS = 5_700
MEDQA_EXPECTED_ROWS = 1_273


def _dependencies() -> tuple[Any, Any]:
    import datasets  # type: ignore
    from huggingface_hub import HfApi  # type: ignore

    if datasets.__version__ != DATASETS_VERSION:
        raise RuntimeError(
            f"dataset preparation requires datasets=={DATASETS_VERSION}; "
            f"found {datasets.__version__}"
        )
    return datasets, HfApi


def resolve_revisions(source_names: Sequence[str]) -> dict[str, str]:
    _, api_class = _dependencies()
    api = api_class()
    revisions = {}
    for name in source_names:
        repo, _ = SOURCES[name]
        revision = api.dataset_info(repo_id=repo).sha
        if not revision:
            raise RuntimeError(f"Hugging Face did not resolve a commit SHA for {repo}")
        revisions[name] = str(revision)
    return revisions


def load_source(
    name: str, split: str, revision: str, *, config: str | None = None
) -> Iterable[Mapping[str, Any]]:
    datasets, _ = _dependencies()
    repo, default_config = SOURCES[name]
    kwargs: dict[str, Any] = {"split": split, "revision": revision}
    selected_config = config if config is not None else default_config
    if selected_config is not None:
        kwargs["name"] = selected_config
    return datasets.load_dataset(repo, **kwargs)


def source_configs(name: str, revision: str) -> list[str]:
    datasets, _ = _dependencies()
    repo, _ = SOURCES[name]
    return sorted(datasets.get_dataset_config_names(repo, revision=revision))


def _source_id(row: Mapping[str, Any], index: int) -> Any:
    return row.get(
        "id",
        row.get("unique_id", row.get("problem_id", row.get("question_id", index))),
    )


def _base_row(
    *, task: str, question: str, answer: Any, repo: str, revision: str,
    split: str, source_id: Any, source_row_sha256: str, solution: Any = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": stable_row_id(task, repo, revision, split, source_id),
        "task": task,
        "question": question.strip(),
        "gold_answer": str(answer).strip(),
        "source_repo": repo,
        "source_revision": revision,
        "source_split": split,
        "source_id": str(source_id),
        "source_row_sha256": source_row_sha256,
    }
    if solution is not None and str(solution).strip():
        result["gold_solution"] = str(solution).strip()
    return result


def canonicalize_benchmark_row(
    name: str,
    row: Mapping[str, Any],
    *,
    revision: str,
    split: str,
    index: int,
    source_config: str | None = None,
) -> dict[str, Any]:
    repo, _ = SOURCES[name]
    source_id = _source_id(row, index)
    source_row_sha256 = sha256_text(canonical_json(dict(row)))
    if name in {"arc_challenge", "openbookqa"}:
        arc_row = dict(row)
        if name == "openbookqa":
            arc_row["question"] = row.get("question_stem")
        question, answer = canonicalize_arc_question(arc_row)
        return _base_row(task=name, question=question, answer=answer, repo=repo,
                         revision=revision, split=split, source_id=source_id,
                         source_row_sha256=source_row_sha256)
    if name == "gsm8k":
        solution = str(row["answer"])
        if "####" not in solution:
            raise ValueError("GSM8K answer lacks canonical #### delimiter")
        answer = solution.rsplit("####", 1)[1].strip()
        return _base_row(task=name, question=str(row["question"]), answer=answer,
                         solution=solution, repo=repo, revision=revision,
                         split=split, source_id=source_id,
                         source_row_sha256=source_row_sha256)
    if name in {"math_algebra", "math500"}:
        question = row.get("problem", row.get("question"))
        answer = row.get("answer")
        solution = row.get("solution")
        if answer is None:
            # MATH train rows canonically expose the worked solution; retain it
            # while using its final boxed expression as the public gold answer.
            answer = extract_final_answer(str(solution))
            if answer is None:
                raise ValueError("MATH row lacks answer and final boxed solution")
        return _base_row(task=name, question=str(question), answer=answer,
                         solution=solution, repo=repo, revision=revision,
                         split=split, source_id=source_id,
                         source_row_sha256=source_row_sha256)
    if name == "mmlu_redux":
        if source_config is None:
            raise ValueError("MMLU-Redux row requires its subject configuration")
        choices = row.get("choices")
        if not isinstance(choices, Sequence) or isinstance(choices, str):
            raise ValueError("MMLU-Redux choices must be a sequence")
        if len(choices) != 4:
            raise ValueError("MMLU-Redux row must have exactly four choices")
        answer_index = row.get("answer")
        if not isinstance(answer_index, int) or not 0 <= answer_index < len(choices):
            raise ValueError("MMLU-Redux answer must be an index from 0 to 3")
        labels = ["A", "B", "C", "D"]
        question = str(row.get("question", "")).strip()
        if not question:
            raise ValueError("MMLU-Redux row lacks a question")
        prompt = question + "\n" + "\n".join(
            f"{label}. {str(choice).strip()}"
            for label, choice in zip(labels, choices, strict=True)
        )
        result = _base_row(
            task=name,
            question=prompt,
            answer=labels[answer_index],
            repo=repo,
            revision=revision,
            split=split,
            source_id=f"{source_config}:{index}",
            source_row_sha256=source_row_sha256,
        )
        result["source_config"] = source_config
        suggested = row.get("correct_answer")
        secondary_gold = None
        if isinstance(suggested, str):
            normalized_suggestion = suggested.strip()
            if normalized_suggestion.isdigit() and 0 <= int(normalized_suggestion) < 4:
                secondary_gold = labels[int(normalized_suggestion)]
            elif normalized_suggestion.upper() in labels:
                secondary_gold = normalized_suggestion.upper()
            else:
                normalized_choices = [str(choice).strip() for choice in choices]
                if normalized_suggestion in normalized_choices:
                    secondary_gold = labels[normalized_choices.index(normalized_suggestion)]
        error_type = row.get("error_type")
        original_gold = labels[answer_index]
        corrected_gold = (
            secondary_gold if error_type == "wrong_groundtruth" else None
        )
        if corrected_gold is not None:
            result["gold_answer"] = corrected_gold
        single_choice_scorable = (
            error_type not in {"no_correct_answer", "multiple_correct_answers"}
            and not (error_type == "wrong_groundtruth" and corrected_gold is None)
        )
        result["benchmark_labels"] = {
            "subject": source_config,
            "original_answer_index": answer_index,
            "error_type": error_type,
            "original_gold_answer": original_gold,
            "suggested_correct_answer": row.get("correct_answer"),
            "suggested_correct_answer_label": secondary_gold,
            "primary_gold_source": (
                "redux_suggested_correction"
                if corrected_gold is not None
                else "original_mmlu_answer"
            ),
            "single_choice_scorable": single_choice_scorable,
            "potential_reason": row.get("potential_reason"),
            "annotation_source": row.get("source"),
        }
        return result
    if name == "medqa":
        choices = [row.get(f"ending{index}") for index in range(4)]
        if any(not isinstance(choice, str) or not choice.strip() for choice in choices):
            raise ValueError("MedQA row requires ending0 through ending3")
        answer_index = row.get("label")
        if not isinstance(answer_index, int) or not 0 <= answer_index < 4:
            raise ValueError("MedQA label must be an index from 0 to 3")
        question = str(row.get("sent1", "")).strip()
        if not question:
            raise ValueError("MedQA row lacks sent1")
        labels = ["A", "B", "C", "D"]
        prompt = question + "\n" + "\n".join(
            f"{label}. {choice.strip()}"
            for label, choice in zip(labels, choices, strict=True)
        )
        result = _base_row(
            task=name,
            question=prompt,
            answer=labels[answer_index],
            repo=repo,
            revision=revision,
            split=split,
            source_id=source_id,
            source_row_sha256=source_row_sha256,
        )
        result["benchmark_labels"] = {
            "original_answer_index": answer_index,
            "secondary_sentence": row.get("sent2"),
        }
        return result
    raise KeyError(name)


def deterministic_dev_split(
    rows: Sequence[dict[str, Any]], count: int, *, seed: int, task: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if count < 0 or count >= len(rows):
        raise ValueError(f"dev count must be in [0, {len(rows) - 1}] for {task}")
    ranked = sorted(
        rows,
        key=lambda row: sha256_text(f"{seed}\0{task}\0{row['id']}"),
    )
    dev_ids = {row["id"] for row in ranked[:count]}
    return (
        [row for row in rows if row["id"] not in dev_ids],
        [row for row in rows if row["id"] in dev_ids],
    )


def _canonicalize_rows(
    name: str,
    rows: Iterable[Mapping[str, Any]],
    *,
    revision: str,
    split: str,
    exclude_invalid: bool,
    source_config: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    canonical: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        try:
            canonical.append(
                canonicalize_benchmark_row(
                    name,
                    row,
                    revision=revision,
                    split=split,
                    index=index,
                    source_config=source_config,
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            if not exclude_invalid:
                raise ValueError(
                    f"invalid official evaluation row {name}/{split}/{index}: {error}"
                ) from error
            exclusions.append(
                {
                    "reason": "invalid_canonical_training_row",
                    "task": name,
                    "source_repo": SOURCES[name][0],
                    "source_revision": revision,
                    "source_split": split,
                    "source_config": source_config,
                    "source_id": str(_source_id(row, index)),
                    "source_row_sha256": sha256_text(canonical_json(dict(row))),
                    "error": str(error),
                }
            )
    return canonical, exclusions


def _deduplicate(
    groups: Sequence[tuple[str, list[dict[str, Any]]]]
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    seen: dict[str, tuple[str, str]] = {}
    kept: dict[str, list[dict[str, Any]]] = defaultdict(list)
    exclusions: list[dict[str, Any]] = []
    for group_name, rows in groups:
        for row in rows:
            identity = normalize_question(row["question"])
            if identity in seen:
                prior_group, prior_id = seen[identity]
                if group_name.startswith("eval/") and prior_group.startswith("eval/"):
                    kept[group_name].append(row)
                    exclusions.append(
                        {
                            "reason": "normalized_exact_question_duplicate_retained_eval",
                            "group": group_name,
                            "id": row["id"],
                            "also_in_group": prior_group,
                            "also_id": prior_id,
                        }
                    )
                    continue
                exclusions.append({
                    "reason": "normalized_exact_question_duplicate",
                    "group": group_name,
                    "id": row["id"],
                    "kept_group": prior_group,
                    "kept_id": prior_id,
                })
                continue
            seen[identity] = (group_name, row["id"])
            kept[group_name].append(row)
    return dict(kept), exclusions


def prepare_ood_evaluation(
    revisions: Mapping[str, str],
) -> list[tuple[str, list[dict[str, Any]]]]:
    configs = source_configs("mmlu_redux", revisions["mmlu_redux"])
    if len(configs) != MMLU_REDUX_EXPECTED_CONFIGS:
        raise ValueError(
            f"MMLU-Redux expected {MMLU_REDUX_EXPECTED_CONFIGS} configs, "
            f"found {len(configs)}"
        )
    mmlu_rows: list[dict[str, Any]] = []
    for config in configs:
        raw = load_source(
            "mmlu_redux", "test", revisions["mmlu_redux"], config=config
        )
        rows, invalid = _canonicalize_rows(
            "mmlu_redux",
            raw,
            revision=revisions["mmlu_redux"],
            split="test",
            exclude_invalid=False,
            source_config=config,
        )
        assert not invalid
        mmlu_rows.extend(rows)
    if len(mmlu_rows) != MMLU_REDUX_EXPECTED_ROWS:
        raise ValueError(
            f"MMLU-Redux expected {MMLU_REDUX_EXPECTED_ROWS} test rows, "
            f"found {len(mmlu_rows)}"
        )

    medqa_raw = load_source("medqa", "test", revisions["medqa"])
    medqa_rows, invalid = _canonicalize_rows(
        "medqa",
        medqa_raw,
        revision=revisions["medqa"],
        split="test",
        exclude_invalid=False,
    )
    assert not invalid
    if len(medqa_rows) != MEDQA_EXPECTED_ROWS:
        raise ValueError(
            f"MedQA expected {MEDQA_EXPECTED_ROWS} test rows, found {len(medqa_rows)}"
        )
    return [("eval/mmlu_redux", mmlu_rows), ("eval/medqa", medqa_rows)]


def prepare_benchmarks(
    revisions: Mapping[str, str], *, dev_count: int, seed: int, include_ood: bool = False
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    train_groups: list[tuple[str, list[dict[str, Any]]]] = []
    dev_groups: list[tuple[str, list[dict[str, Any]]]] = []
    canonicalization_exclusions: list[dict[str, Any]] = []
    for name in ("gsm8k", "math_algebra", "arc_challenge"):
        raw = load_source(name, "train", revisions[name])
        rows, invalid = _canonicalize_rows(
            name,
            raw,
            revision=revisions[name],
            split="train",
            exclude_invalid=True,
        )
        canonicalization_exclusions.extend(invalid)
        train, dev = deterministic_dev_split(rows, min(dev_count, len(rows) - 1),
                                             seed=seed, task=name)
        train_groups.append((f"phase2_train/{name}", train))
        dev_groups.append((f"phase2_dev/{name}", dev))
    eval_groups: list[tuple[str, list[dict[str, Any]]]] = []
    for name, split in (("gsm8k", "test"), ("math500", "test"),
                        ("arc_challenge", "test"), ("openbookqa", "test")):
        raw = load_source(name, split, revisions[name])
        rows, invalid = _canonicalize_rows(
            name,
            raw,
            revision=revisions[name],
            split=split,
            exclude_invalid=False,
        )
        assert not invalid
        eval_groups.append((f"eval/{name}", rows))
    if include_ood:
        eval_groups.extend(prepare_ood_evaluation(revisions))
    # Preserve official evaluation rows if public sources accidentally overlap;
    # remove the collision from development/training rather than burning eval.
    kept, dedup_exclusions = _deduplicate([*eval_groups, *dev_groups, *train_groups])
    _add_combined_phase2(kept)
    return kept, [*canonicalization_exclusions, *dedup_exclusions]


def _add_combined_phase2(groups: dict[str, list[dict[str, Any]]]) -> None:
    """Add deterministic trainer-facing files while retaining task shards."""
    for split in ("train", "dev"):
        combined: list[dict[str, Any]] = []
        for task in ("gsm8k", "math_algebra", "arc_challenge"):
            combined.extend(groups.get(f"phase2_{split}/{task}", []))
        groups[f"phase2/{split}"] = combined


def _question_index(rows_by_group: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, tuple[str, ...]]:
    index: dict[str, set[str]] = defaultdict(set)
    for rows in rows_by_group.values():
        for row in rows:
            normalized = normalize_question(str(row["question"]))
            candidates = {normalized}
            if "\n" in str(row["question"]):
                candidates.add(normalize_question(str(row["question"]).splitlines()[0]))
            for candidate in candidates:
                first = re.search(r"\w+", candidate)
                if first:
                    index[first.group(0)].add(candidate)
    return {key: tuple(sorted(values, key=lambda value: (-len(value), value)))
            for key, values in index.items()}


def _matching_benchmark(text: str, question_index: Mapping[str, Sequence[str]]) -> str | None:
    normalized = normalize_question(text)
    words = set(re.findall(r"\w+", normalized))
    for first in sorted(words):
        for question in question_index.get(first, ()):
            if question in normalized:
                return question
    return None


def prepare_openhermes(
    rows: Sequence[Mapping[str, Any]], *, revision: str,
    benchmark_rows: Mapping[str, Sequence[Mapping[str, Any]]], train_count: int,
    dev_count: int, seed: int, mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    question_index = _question_index(benchmark_rows)
    selected: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    seen_rendered: dict[str, tuple[str, int]] = {}
    repo, _ = SOURCES["openhermes"]
    for index in indices:
        raw = rows[index]
        conversations = raw.get("conversations", raw.get("messages"))
        if not isinstance(conversations, Sequence) or isinstance(conversations, str):
            exclusions.append({"reason": "invalid_conversation", "source_index": index})
            continue
        text = render_openhermes(conversations, mode)
        if not text:
            exclusions.append({"reason": "empty_render", "source_index": index})
            continue
        match = _matching_benchmark(text, question_index)
        if match is not None:
            exclusions.append({"reason": "benchmark_question_substring", "source_index": index,
                               "matched_question_sha256": sha256_text(match)})
            continue
        source_id = _source_id(raw, index)
        text_sha256 = sha256_text(text)
        normalized_text_sha256 = sha256_text(normalize_question(text))
        if normalized_text_sha256 in seen_rendered:
            kept_id, kept_index = seen_rendered[normalized_text_sha256]
            exclusions.append(
                {
                    "reason": "duplicate_rendered_text",
                    "source_index": index,
                    "source_id": str(source_id),
                    "text_sha256": text_sha256,
                    "normalized_text_sha256": normalized_text_sha256,
                    "kept_id": kept_id,
                    "kept_source_index": kept_index,
                }
            )
            continue
        row_id = stable_row_id(
            "openhermes",
            repo,
            revision,
            "train",
            canonical_json({"source_id": str(source_id), "source_index": index}),
        )
        seen_rendered[normalized_text_sha256] = (row_id, index)
        selected.append({
            "id": row_id,
            "task": "openhermes",
            "text": text,
            "source_repo": repo,
            "source_revision": revision,
            "source_split": "train",
            "source_id": str(source_id),
            "source_index": index,
            "source_row_sha256": sha256_text(canonical_json(dict(raw))),
            "render_mode": mode,
            "text_sha256": text_sha256,
            "normalized_text_sha256": normalized_text_sha256,
        })
        if len(selected) == train_count + dev_count:
            break
    if len(selected) != train_count + dev_count:
        raise ValueError(
            f"only {len(selected)} eligible OpenHermes rows for requested "
            f"{train_count} train + {dev_count} dev"
        )
    return selected[:train_count], selected[train_count:], exclusions


def _write_jsonl(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    output_root: Path | None = None,
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(canonical_json(row) + "\n" for row in rows).encode("utf-8")
    path.write_bytes(payload)
    recorded_path = path.relative_to(output_root) if output_root is not None else path
    return {"path": str(recorded_path), "rows": len(rows), "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest()}


def resolve_artifact_path(output_root: Path, recorded_path: str | Path) -> Path:
    """Resolve new relative and legacy absolute manifest artifact paths."""
    path = Path(recorded_path)
    return path if path.is_absolute() else output_root / path


def _load_jsonl_tree(root: Path) -> dict[str, list[dict[str, Any]]]:
    result = {}
    for path in sorted(root.rglob("*.jsonl")):
        relative = str(path.relative_to(root).with_suffix(""))
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        question_rows = [row for row in rows if isinstance(row.get("question"), str)]
        if question_rows:
            result[relative] = question_rows
    return result


def run(args: argparse.Namespace) -> Path:
    output = args.output_dir
    if output.exists():
        raise FileExistsError(f"refusing to overwrite immutable output directory: {output}")
    source_names = (
        list(CORE_SOURCE_NAMES)
        + (list(OOD_SOURCE_NAMES) if args.include_ood else [])
        if args.phase in {"all", "benchmarks"}
        else ["openhermes"]
    )
    revisions = resolve_revisions(source_names)
    pending_artifacts: list[tuple[Path, Sequence[Mapping[str, Any]]]] = []
    choices = {"seed": args.seed, "benchmark_dev_count": args.benchmark_dev_count,
               "openhermes_train_count": args.openhermes_train_count,
               "openhermes_dev_count": args.openhermes_dev_count,
               "openhermes_mode": args.openhermes_mode,
               "include_ood": args.include_ood,
               "mmlu_redux_gold_policy": (
                   "use parseable Redux correction for wrong_groundtruth; retain "
                   "original and corrected labels; filter single_choice_scorable=false"
                   if args.include_ood else None
               ),
               "answer_equivalence": SYMBOLIC_EQUIVALENCE_POLICY,
               "decontamination": "normalized exact benchmark-question substring; bounded, not complete"}
    benchmark_rows: dict[str, list[dict[str, Any]]]
    benchmark_input: dict[str, Any] | None = None
    exclusions: list[dict[str, Any]] = []
    if args.phase in {"all", "benchmarks"}:
        benchmark_rows, dedup_exclusions = prepare_benchmarks(
            revisions,
            dev_count=args.benchmark_dev_count,
            seed=args.seed,
            include_ood=args.include_ood,
        )
        exclusions.extend(dedup_exclusions)
        for group, rows in sorted(benchmark_rows.items()):
            pending_artifacts.append((Path(f"{group}.jsonl"), rows))
    else:
        if args.benchmark_dir is None:
            raise ValueError("--phase phase1 requires --benchmark-dir")
        benchmark_rows = _load_jsonl_tree(args.benchmark_dir)
        benchmark_manifest = args.benchmark_dir / "manifest.json"
        if not benchmark_manifest.is_file():
            raise ValueError("--benchmark-dir must contain manifest.json")
        manifest_payload = benchmark_manifest.read_bytes()
        benchmark_input = {
            "manifest_path": str(benchmark_manifest),
            "manifest_sha256": hashlib.sha256(manifest_payload).hexdigest(),
        }
    if args.phase in {"all", "phase1"}:
        raw = load_source("openhermes", "train", revisions["openhermes"])
        train, dev, phase1_exclusions = prepare_openhermes(
            raw, revision=revisions["openhermes"], benchmark_rows=benchmark_rows,
            train_count=args.openhermes_train_count, dev_count=args.openhermes_dev_count,
            seed=args.seed, mode=args.openhermes_mode,
        )
        exclusions.extend(phase1_exclusions)
        pending_artifacts.append((Path("phase1/train.jsonl"), train))
        pending_artifacts.append((Path("phase1/dev.jsonl"), dev))
    pending_artifacts.append((Path("exclusions.jsonl"), exclusions))

    # Create the immutable destination only after every remote read, transform,
    # and schema validation succeeds, avoiding a misleading partial output.
    output.mkdir(parents=True)
    artifacts = [
        _write_jsonl(output / relative_path, rows, output_root=output)
        for relative_path, rows in pending_artifacts
    ]
    source_manifest = {
        name: {
            "repo": SOURCES[name][0],
            "config": SOURCES[name][1],
            "revision": revision,
        }
        for name, revision in revisions.items()
    }
    if "mmlu_redux" in source_manifest:
        source_manifest["mmlu_redux"]["configs"] = sorted(
            {
                str(row["source_config"])
                for row in benchmark_rows.get("eval/mmlu_redux", [])
            }
        )
    manifest = {
        "schema_version": 1,
        "datasets_version": DATASETS_VERSION,
        "phase": args.phase,
        "sources": source_manifest,
        "choices": choices,
        "artifacts": artifacts,
    }
    if benchmark_input is not None:
        manifest["benchmark_input"] = benchmark_input
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("all", "benchmarks", "phase1"), default="all")
    parser.add_argument("--benchmark-dir", type=Path)
    parser.add_argument("--openhermes-train-count", type=int, default=30_000)
    parser.add_argument("--openhermes-dev-count", type=int, default=256)
    parser.add_argument("--benchmark-dev-count", type=int, default=64)
    parser.add_argument("--openhermes-mode", choices=("conversation", "instruction"),
                        default="conversation")
    ood = parser.add_mutually_exclusive_group()
    ood.add_argument(
        "--include-ood",
        dest="include_ood",
        action="store_true",
        help="include full MMLU-Redux 2.0 and MedQA test sets (default)",
    )
    ood.add_argument(
        "--no-include-ood",
        dest="include_ood",
        action="store_false",
        help="omit optional MMLU-Redux 2.0 and MedQA evaluation sets",
    )
    parser.set_defaults(include_ood=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    for field in ("openhermes_train_count", "openhermes_dev_count", "benchmark_dev_count"):
        if getattr(args, field) < 0:
            parser.error(f"--{field.replace('_', '-')} must be non-negative")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    print(run(parse_args(argv)))


if __name__ == "__main__":
    main()
