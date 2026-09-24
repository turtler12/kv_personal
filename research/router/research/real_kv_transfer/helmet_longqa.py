"""Pinned HELMET InfiniteBench LongQA multiple-choice freeze and scorer.

The freeze mirrors HELMET's ``infbench_choice_eng_65326`` preprocessing:
two deterministic demonstrations, Llama-2-compatible 65,326-token document
truncation, the official prompt, Llama chat formatting, and a 65,526-token
model-input cap (65,536 context minus 10 generation tokens).

The sequential sparse-exact runner consumes the resulting JSONL directly.
Its A/B/C/D constrained first-token rule is a paired, deterministic adaptation
of HELMET's requested one-letter greedy answer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import string
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from .artifacts import sha256_file
from .llama_8b_to_70b_probe import (
    SOURCE_MODEL_ID,
    SOURCE_REVISION,
    TARGET_MODEL_ID,
    TARGET_REVISION,
)
from .llama_8b_to_70b_saliency_longbench_v2 import (
    SCHEMA_VERSION as TARGET_ARTIFACT_SCHEMA,
    blend_choice_logprobs,
)
from .longbench_v2 import stable_json_sha256, text_sha256
from .ruler_recall import atomic_write_json, atomic_write_jsonl, read_jsonl

CASE_SCHEMA = "kv-transfer-helmet-longqa-case/v1"
FREEZE_SCHEMA = "kv-transfer-helmet-longqa-freeze/v1"
REPORT_SCHEMA = "kv-transfer-helmet-longqa-report/v1"

HELMET_REPOSITORY = "https://github.com/princeton-nlp/HELMET"
HELMET_REVISION = "aeadacc6593e9a222a84b0660b186a4e23d2efda"
DATASET_ID = "xinrongzhang2022/InfiniteBench"
DATASET_REVISION = "90f0394333616266d9fe85824ceaf505093cbaa5"
DATASET_SPLIT = "longbook_choice_eng"
DATASET_URL = (
    "https://huggingface.co/datasets/xinrongzhang2022/InfiniteBench/resolve/"
    f"{DATASET_REVISION}/longbook_choice_eng.jsonl"
)
LLAMA2_TOKENIZER_MIRROR = "NousResearch/Llama-2-7b-hf"
LLAMA2_TOKENIZER_REVISION = "8efe6c9b93655b934e27bd9981e3ec13e55aee9d"

UPSTREAM_CASE_COUNT = 229
SEED = 42
SHOTS = 2
DOCUMENT_MAX_TOKENS = 65_326
CONTEXT_WINDOW = 65_536
GENERATION_MAX_TOKENS = 10
MODEL_INPUT_MAX_TOKENS = CONTEXT_WINDOW - GENERATION_MAX_TOKENS
POSTFIX_TEXT = " ... [the rest of the text is omitted]"
QUESTION_MARKER = "\n\nQuestion: "
CATEGORY = "Single-Document QA"
LENGTH_BUCKET = "helmet_64k"
SEQUENTIAL_EXECUTION = "non_resident_source_then_target"
TARGET_DECODING = "constrained_choice_token_logits"

USER_TEMPLATE = (
    "You are given a story and a question with multiple choices. Choose the best "
    "answer from the options provided. Only one of the following options is "
    "correct, output the answer using one single letter (A, B, C, or D). Don't say "
    "anything else.\n\n{demo}{context}\n\nQuestion: {question}\nOptions:\n{options}"
)


def _read_upstream(path: Path | None) -> tuple[list[dict[str, Any]], str]:
    if path is None:
        with urllib.request.urlopen(DATASET_URL) as response:  # noqa: S310
            raw = response.read()
    else:
        raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("InfiniteBench JSONL must contain objects")
    return cast(list[dict[str, Any]], rows), hashlib.sha256(raw).hexdigest()


def _row_id(row: Mapping[str, Any]) -> int:
    value = row.get("id")
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("InfiniteBench row id must be an integer")
    return value


def _processed_row(row: Mapping[str, Any]) -> dict[str, Any]:
    options = row.get("options")
    answers = row.get("answer")
    if not (
        isinstance(options, list)
        and len(options) == 4
        and all(isinstance(value, str) and value for value in options)
    ):
        raise ValueError(f"{_row_id(row)}: options must contain four strings")
    if not (
        isinstance(answers, list)
        and answers
        and isinstance(answers[0], str)
        and answers[0] in options
    ):
        raise ValueError(f"{_row_id(row)}: answer must identify one option")
    context = row.get("context")
    question = row.get("input")
    if not isinstance(context, str) or not isinstance(question, str):
        raise ValueError(f"{_row_id(row)}: context/input must be strings")
    answer = "ABCD"[options.index(answers[0])]
    return {
        **dict(row),
        "question": question,
        "options_text": "A. {}\nB. {}\nC. {}\nD. {}".format(*options),
        "expected_answer": answer,
        "helmet_answers": [answer, f"{answer}. {answers[0]}"],
    }


def _official_demo_order(rows: Sequence[Mapping[str, Any]], *, seed: int) -> list[int]:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - benchmark hosts include NumPy.
        raise RuntimeError("NumPy is required to reproduce datasets.Dataset.shuffle") from exc
    return [int(value) for value in np.random.default_rng(seed).permutation(len(rows))]


def _demo_text(
    row: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    shots: int,
) -> tuple[str, list[int]]:
    row_id = _row_id(row)
    eligible = [candidate for candidate in rows if _row_id(candidate) != row_id]
    permutation = _official_demo_order(eligible, seed=seed)
    selected = [eligible[index] for index in permutation[:shots]]
    demos = "\n\n".join(
        "[story text]\nQuestion: {question}\nOptions:\n{options_text}\nAnswer: "
        "{expected_answer}".format(**demo)
        for demo in selected
    )
    return (
        f"For example:\n\n{demos}\n\nNow, read the following story:\n\n",
        [_row_id(demo) for demo in selected],
    )


def _token_ids(tokenizer: Any, text: str, *, add_special_tokens: bool) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    return [int(value) for value in ids]


def _offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokenizer(text, return_offsets_mapping=True)
    ids = [int(value) for value in encoded["input_ids"]]
    offsets: list[tuple[int, int]] = []
    for pair in encoded["offset_mapping"]:
        if len(pair) != 2:
            raise ValueError("tokenizer offset must contain exactly two integers")
        offsets.append((int(pair[0]), int(pair[1])))
    if len(ids) != len(offsets):
        raise ValueError("tokenizer offsets do not align with token IDs")
    return ids, offsets


def truncate_document_like_helmet(context: str, llama2_tokenizer: Any) -> str:
    """Apply HELMET's pinned Llama-2 document-only truncation exactly."""

    ids, offsets = _offsets(llama2_tokenizer, context)
    if len(ids) < CONTEXT_WINDOW:
        raise ValueError("HELMET LongQA source document is shorter than 65,536 tokens")
    if len(ids) <= DOCUMENT_MAX_TOKENS:
        return context
    separator_length = len(
        _token_ids(llama2_tokenizer, POSTFIX_TEXT, add_special_tokens=True)
    )
    cutoff_index = DOCUMENT_MAX_TOKENS - separator_length
    if cutoff_index < 0 or cutoff_index >= len(offsets):
        raise ValueError("invalid HELMET document truncation boundary")
    return context[: offsets[cutoff_index][1]] + POSTFIX_TEXT


def render_official_chat(
    row: Mapping[str, Any], *, context: str, demo: str, tokenizer: Any
) -> str:
    user_text = USER_TEMPLATE.format(
        demo=demo,
        context=context,
        question=row["question"],
        options=row["options_text"],
    )
    return str(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
    )


def fit_model_input_like_helmet(
    row: Mapping[str, Any],
    *,
    context: str,
    demo: str,
    tokenizer: Any,
) -> tuple[str, str, int]:
    """Mirror HELMET's model-tokenizer-specific context trim and chat render."""

    rendered = render_official_chat(row, context=context, demo=demo, tokenizer=tokenizer)
    ids = _token_ids(tokenizer, rendered, add_special_tokens=False)
    removed = 0
    if len(ids) > MODEL_INPUT_MAX_TOKENS:
        removed = len(ids) - MODEL_INPUT_MAX_TOKENS
        _, offsets = _offsets(tokenizer, context)
        if removed <= 0 or removed > len(offsets):
            raise ValueError("invalid HELMET model-input truncation boundary")
        context = context[: offsets[-removed][0]]
        rendered = render_official_chat(
            row, context=context, demo=demo, tokenizer=tokenizer
        )
        ids = _token_ids(tokenizer, rendered, add_special_tokens=False)
    if len(ids) > MODEL_INPUT_MAX_TOKENS:
        raise ValueError("HELMET prompt still exceeds the official model-input cap")
    return context, rendered, removed


def make_case(
    row: Mapping[str, Any],
    *,
    all_rows: Sequence[Mapping[str, Any]],
    permutation: Sequence[int],
    llama2_tokenizer: Any,
    source_tokenizer: Any,
    target_tokenizer: Any,
    seed: int = SEED,
    shots: int = SHOTS,
) -> dict[str, Any]:
    processed = _processed_row(row)
    context = truncate_document_like_helmet(str(processed["context"]), llama2_tokenizer)
    demo, demo_ids = _demo_text(processed, all_rows, seed=seed, shots=shots)
    target_context, target_prompt, target_removed = fit_model_input_like_helmet(
        processed,
        context=context,
        demo=demo,
        tokenizer=target_tokenizer,
    )
    # The evaluated target owns chat formatting.  The source selector consumes
    # that exact rendered byte string through its tokenizer; allowing each
    # model to render its own template would make the paired prompt differ.
    source_prompt = target_prompt
    source_ids = _token_ids(source_tokenizer, source_prompt, add_special_tokens=False)
    target_ids = _token_ids(target_tokenizer, target_prompt, add_special_tokens=False)
    if source_ids != target_ids:
        raise ValueError(f"{_row_id(processed)}: source/target prompt token IDs differ")
    if QUESTION_MARKER not in source_prompt:
        raise ValueError(f"{_row_id(processed)}: official question marker is missing")
    if len(source_prompt) < 2:
        raise ValueError("rendered HELMET prompt is unexpectedly short")
    rid = _row_id(processed)
    return {
        "schema_version": CASE_SCHEMA,
        "id": f"infbench-choice-{rid}",
        "upstream_id": rid,
        "category": CATEGORY,
        "benchmark_category": "HELMET LongQA",
        "length_bucket": LENGTH_BUCKET,
        "prefix": source_prompt[:-1],
        "probe": source_prompt[-1:],
        "question_marker": QUESTION_MARKER,
        "tokenization_add_special_tokens": False,
        "prompt_sha256": text_sha256(source_prompt),
        "expected_answer": processed["expected_answer"],
        "helmet_answers": processed["helmet_answers"],
        "options": list(processed["options"]),
        "question": processed["question"],
        "source_token_count": len(source_ids),
        "target_token_count": len(target_ids),
        "max_context_tokens": MODEL_INPUT_MAX_TOKENS,
        "official_standard_100": rid
        in {_row_id(all_rows[index]) for index in permutation[:100]},
        "provenance": {
            "benchmark": "HELMET",
            "helmet_repository": HELMET_REPOSITORY,
            "helmet_revision": HELMET_REVISION,
            "dataset": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "dataset_split": DATASET_SPLIT,
            "row_sha256": stable_json_sha256(row),
            "seed": seed,
            "shots": shots,
            "demo_upstream_ids": demo_ids,
            "llama2_tokenizer_mirror": LLAMA2_TOKENIZER_MIRROR,
            "llama2_tokenizer_revision": LLAMA2_TOKENIZER_REVISION,
            "llama2_compatibility_role": "ungated mirror of HELMET's gated preprocessing tokenizer",
            "document_max_tokens": DOCUMENT_MAX_TOKENS,
            "context_window": CONTEXT_WINDOW,
            "generation_max_tokens": GENERATION_MAX_TOKENS,
            "model_input_max_tokens": MODEL_INPUT_MAX_TOKENS,
            "model_specific_tokens_removed": target_removed,
            "source_model_specific_tokens_removed": target_removed,
            "use_chat_template": True,
        },
    }


def validate_cases(cases: Sequence[Mapping[str, Any]]) -> None:
    if not cases or len(cases) > UPSTREAM_CASE_COUNT:
        raise ValueError(f"HELMET LongQA freeze must contain 1..{UPSTREAM_CASE_COUNT} cases")
    seen: set[str] = set()
    upstream_seen: set[int] = set()
    for case in cases:
        if case.get("schema_version") != CASE_SCHEMA:
            raise ValueError("invalid HELMET LongQA case schema")
        case_id = str(case.get("id", ""))
        if not case_id or case_id in seen:
            raise ValueError("HELMET case IDs must be non-empty and unique")
        seen.add(case_id)
        upstream_id = case.get("upstream_id")
        if isinstance(upstream_id, bool) or not isinstance(upstream_id, int):
            raise ValueError("HELMET upstream IDs must be integers")
        if upstream_id in upstream_seen:
            raise ValueError("duplicate HELMET upstream ID")
        upstream_seen.add(upstream_id)
        if case.get("category") != CATEGORY or case.get("length_bucket") != LENGTH_BUCKET:
            raise ValueError("invalid HELMET benchmark slice metadata")
        if case.get("expected_answer") not in set("ABCD"):
            raise ValueError("invalid HELMET expected answer")
        if case.get("question_marker") != QUESTION_MARKER:
            raise ValueError("invalid HELMET question marker")
        if case.get("tokenization_add_special_tokens") is not False:
            raise ValueError("HELMET rendered chat must not receive extra special tokens")
        if not isinstance(case.get("official_standard_100"), bool):
            raise ValueError("HELMET standard-100 membership must be boolean")
        prefix, probe = case.get("prefix"), case.get("probe")
        if not isinstance(prefix, str) or not isinstance(probe, str) or not probe:
            raise ValueError("HELMET prompt split is invalid")
        if QUESTION_MARKER not in prefix or not case.get("prompt_sha256"):
            raise ValueError("HELMET prompt metadata is incomplete")
        for key in ("source_token_count", "target_token_count"):
            value = case.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("HELMET token counts must be integers")
            if not 0 < value <= MODEL_INPUT_MAX_TOKENS:
                raise ValueError("HELMET token count exceeds the official cap")
        provenance = case.get("provenance")
        if not isinstance(provenance, dict):
            raise ValueError("HELMET provenance is missing")
        if (
            provenance.get("helmet_revision") != HELMET_REVISION
            or provenance.get("dataset_revision") != DATASET_REVISION
        ):
            raise ValueError("HELMET provenance revision changed")
    if len(cases) == UPSTREAM_CASE_COUNT and sum(
        bool(case["official_standard_100"]) for case in cases
    ) != 100:
        raise ValueError("full HELMET freeze must contain exactly 100 standard cases")


def freeze(
    *,
    out_dir: Path,
    upstream_jsonl: Path | None = None,
    seed: int = SEED,
    shots: int = SHOTS,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    if seed != SEED or shots != SHOTS:
        raise ValueError("the official HELMET LongQA protocol requires seed=42 and shots=2")
    raw_rows, upstream_sha = _read_upstream(upstream_jsonl)
    if len(raw_rows) != UPSTREAM_CASE_COUNT:
        raise ValueError(
            f"pinned InfiniteBench split has {len(raw_rows)} rows, expected {UPSTREAM_CASE_COUNT}"
        )
    processed_rows = [_processed_row(row) for row in raw_rows]
    permutation = _official_demo_order(processed_rows, seed=seed)
    llama2 = AutoTokenizer.from_pretrained(
        LLAMA2_TOKENIZER_MIRROR,
        revision=LLAMA2_TOKENIZER_REVISION,
        use_fast=True,
    )
    source = AutoTokenizer.from_pretrained(
        SOURCE_MODEL_ID, revision=SOURCE_REVISION, use_fast=True
    )
    target = AutoTokenizer.from_pretrained(
        TARGET_MODEL_ID, revision=TARGET_REVISION, use_fast=True
    )
    cases = [
        make_case(
            row,
            all_rows=processed_rows,
            permutation=permutation,
            llama2_tokenizer=llama2,
            source_tokenizer=source,
            target_tokenizer=target,
            seed=seed,
            shots=shots,
        )
        for row in raw_rows
    ]
    validate_cases(cases)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases_path = out_dir / "cases.jsonl"
    atomic_write_jsonl(cases_path, cases)
    manifest = {
        "schema_version": FREEZE_SCHEMA,
        "benchmark": "HELMET LongQA infbench_choice_eng_65326",
        "helmet_repository": HELMET_REPOSITORY,
        "helmet_revision": HELMET_REVISION,
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "dataset_split": DATASET_SPLIT,
        "upstream_jsonl_sha256": upstream_sha,
        "seed": seed,
        "shots": shots,
        "case_count": len(cases),
        "official_standard_100_count": sum(
            bool(case["official_standard_100"]) for case in cases
        ),
        "document_max_tokens": DOCUMENT_MAX_TOKENS,
        "context_window": CONTEXT_WINDOW,
        "generation_max_tokens": GENERATION_MAX_TOKENS,
        "model_input_max_tokens": MODEL_INPUT_MAX_TOKENS,
        "decoding_adaptation": "constrained A/B/C/D first-token logits",
        "cases_raw_sha256": sha256_file(cases_path),
        "cases_stable_sha256": stable_json_sha256(cases),
        "case_ids_sha256": stable_json_sha256([case["id"] for case in cases]),
        "source_token_count": {
            "min": min(case["source_token_count"] for case in cases),
            "median": statistics.median(case["source_token_count"] for case in cases),
            "max": max(case["source_token_count"] for case in cases),
        },
    }
    atomic_write_json(out_dir / "manifest.json", manifest)
    return manifest


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("quantile requires values")
    return ordered[min(len(ordered) - 1, max(0, int(q * len(ordered))))]


def _normalize_helmet_answer(value: str) -> str:
    lowered = value.lower()
    no_punctuation = "".join(
        character for character in lowered if character not in set(string.punctuation)
    )
    no_articles = re.sub(r"\b(a|an|the)\b", " ", no_punctuation)
    return " ".join(no_articles.split())


def _parse_helmet_output(value: str, prefix: str = "Answer:") -> str | None:
    patterns = (
        re.compile(f"(?:{re.escape(prefix)})(.*)(?:\n|$)", flags=re.IGNORECASE),
        re.compile(r"(?:^)(.*)(?:\n|$)"),
    )
    for pattern in patterns:
        match = pattern.search(value)
        if match is not None:
            parsed = match.group(1).strip()
            parsed = re.sub(
                f"^{re.escape(prefix)}", "", parsed, flags=re.IGNORECASE
            )
            return parsed.strip()
    return None


def _helmet_choice_correct(response: str, case: Mapping[str, Any]) -> bool:
    answers = case.get("helmet_answers")
    if not (
        isinstance(answers, list)
        and len(answers) == 2
        and all(isinstance(answer, str) for answer in answers)
    ):
        raise ValueError("HELMET case answers are missing")
    normalized_answers = {_normalize_helmet_answer(answer) for answer in answers}
    candidates = [response]
    parsed = _parse_helmet_output(response)
    if parsed is not None:
        candidates.append(parsed)
    exact = any(
        _normalize_helmet_answer(candidate) in normalized_answers
        for candidate in candidates
    )
    labeled_option_substring = answers[1].lower() in response.lower()
    return exact or labeled_option_substring


def _bootstrap_quality(
    pairs: Sequence[tuple[int, int]], *, seed: int, samples: int
) -> dict[str, list[float]]:
    if not pairs or samples <= 0:
        raise ValueError("paired bootstrap requires pairs and positive samples")
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("NumPy is required for paired bootstrap scoring") from exc
    pair_array = np.asarray(pairs, dtype=np.int8)
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    retentions: list[float] = []
    for _ in range(samples):
        sampled = pair_array[rng.integers(0, len(pairs), size=len(pairs))]
        candidate_accuracy = float(sampled[:, 0].mean())
        native_accuracy = float(sampled[:, 1].mean())
        deltas.append(candidate_accuracy - native_accuracy)
        if native_accuracy > 0.0:
            retentions.append(candidate_accuracy / native_accuracy)
        elif candidate_accuracy == 0.0:
            retentions.append(1.0)
    if not retentions:
        raise ValueError("paired bootstrap produced no defined quality-retention samples")
    return {
        "absolute_delta_95_ci": [_quantile(deltas, 0.025), _quantile(deltas, 0.975)],
        "relative_retention_95_ci": [
            _quantile(retentions, 0.025),
            _quantile(retentions, 0.975),
        ],
    }


def _validate_target_artifact_identity(
    artifact: Mapping[str, Any],
    *,
    cases_sha256: str,
    expected_case_ids: Sequence[str],
) -> None:
    if len(cases_sha256) != 64:
        raise ValueError("expected cases SHA-256 must be a 64-character digest")
    if artifact.get("schema_version") != TARGET_ARTIFACT_SCHEMA:
        raise ValueError("target artifact schema changed")
    if artifact.get("execution") != SEQUENTIAL_EXECUTION:
        raise ValueError("target artifact execution mode changed")
    if (artifact.get("cases_file") or {}).get("sha256") != cases_sha256:
        raise ValueError("target artifact frozen cases SHA-256 changed")
    if artifact.get("case_ids") != list(expected_case_ids):
        raise ValueError("target artifact selected case IDs changed")
    source = artifact.get("source") or {}
    if (
        source.get("model_id") != SOURCE_MODEL_ID
        or source.get("revision") != SOURCE_REVISION
        or source.get("dtype") != "bfloat16"
    ):
        raise ValueError("target artifact source model identity changed")
    target = artifact.get("target") or {}
    if (
        target.get("model_id") != TARGET_MODEL_ID
        or target.get("revision") != TARGET_REVISION
        or target.get("quantization") != "bitsandbytes-nf4-double-quant"
    ):
        raise ValueError("target artifact target model identity changed")
    shards = target.get("cuda_shards")
    if not isinstance(shards, list) or len(shards) < 2:
        raise ValueError("target artifact must bind at least two CUDA shards")
    config = artifact.get("repair_config") or {}
    expected_method = {
        "cases_sha256": cases_sha256,
        "block_size": 64,
        "selected_token_budget": 39_680,
        "selected_token_fraction": 0.25,
        "category_selected_token_fractions": {CATEGORY: 0.395},
        "min_selected_token_budget": 1_536,
        "raw_head": 128,
        "raw_tail": 128,
        "attention_layer_count": 4,
        "prefill_chunk_size": 2_048,
        "attention_query_chunk_size": 16,
        "attention_query_chunk_policy": "max_chunk_bounded_by_prefix_token_product",
        "attention_query_chunk_token_ceiling": 400_000,
        "block_halo": 8,
        "selector_query_tail_tokens": 0,
        "cache_mode": "sparse_exact",
        "selection_mode": "mean",
        "source_logit_weight": 0.0,
        "category_source_logit_weights": {
            "Multi-Document QA": 0.15,
            CATEGORY: 0.4,
        },
        "execution": SEQUENTIAL_EXECUTION,
    }
    for key, expected_value in expected_method.items():
        if config.get(key) != expected_value:
            raise ValueError(f"target artifact method configuration changed: {key}")


def score_target_artifact(
    cases: Sequence[Mapping[str, Any]],
    artifact: Mapping[str, Any],
    *,
    cases_sha256: str,
    bootstrap_seed: int = SEED,
    bootstrap_samples: int = 10_000,
) -> dict[str, Any]:
    validate_cases(cases)
    expected_case_ids = [str(case["id"]) for case in cases]
    _validate_target_artifact_identity(
        artifact,
        cases_sha256=cases_sha256,
        expected_case_ids=expected_case_ids,
    )
    if artifact.get("complete") is not True:
        raise ValueError("target artifact is incomplete")
    rows = artifact.get("rows")
    if not isinstance(rows, list):
        raise ValueError("target artifact rows are missing")
    expected = {str(case["id"]): str(case["expected_answer"]) for case in cases}
    indexed: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("target artifact row is not an object")
        key = (str(row.get("case_id")), str(row.get("variant")))
        if key[0] not in expected or key[1] not in {
            "target_native",
            "saliency_repaired_kv",
        }:
            raise ValueError(f"unexpected target row {key}")
        if key in indexed:
            raise ValueError(f"duplicate target row {key}")
        if row.get("decoding") != TARGET_DECODING:
            raise ValueError(f"target row decoding changed: {key}")
        indexed[key] = row
    missing = [
        (case_id, variant)
        for case_id in expected
        for variant in ("target_native", "saliency_repaired_kv")
        if (case_id, variant) not in indexed
    ]
    if missing:
        raise ValueError(f"missing target rows: {missing[:5]}")
    pairs: list[tuple[int, int]] = []
    official_greedy_pairs: list[tuple[int, int]] = []
    ratios: list[float] = []
    end_to_end_ratios: list[float] = []
    by_id = {str(case["id"]): case for case in cases}
    for case_id, answer in expected.items():
        native = indexed[(case_id, "target_native")]
        candidate = indexed[(case_id, "saliency_repaired_kv")]
        pairs.append(
            (
                int(candidate.get("prediction") == answer),
                int(native.get("prediction") == answer),
            )
        )
        native_response = native.get("official_greedy_response")
        candidate_response = candidate.get("official_greedy_response")
        if not isinstance(native_response, str) or not isinstance(
            candidate_response, str
        ):
            raise ValueError("target row is missing the official greedy response audit")
        official_greedy_pairs.append(
            (
                int(_helmet_choice_correct(candidate_response, by_id[case_id])),
                int(_helmet_choice_correct(native_response, by_id[case_id])),
            )
        )
        native_ttft = float(native["ttft_ms"])
        candidate_ttft = float(candidate["ttft_ms"])
        if not all(math.isfinite(value) and value > 0.0 for value in (native_ttft, candidate_ttft)):
            raise ValueError("TTFT values must be finite and positive")
        ratios.append(candidate_ttft / native_ttft)
        native_e2e = float(native["end_to_end_ms"])
        candidate_e2e = float(candidate["end_to_end_ms"])
        if not all(
            math.isfinite(value) and value > 0.0
            for value in (native_e2e, candidate_e2e)
        ):
            raise ValueError("end-to-end values must be finite and positive")
        end_to_end_ratios.append(candidate_e2e / native_e2e)
    candidate_correct = sum(pair[0] for pair in pairs)
    native_correct = sum(pair[1] for pair in pairs)
    count = len(pairs)
    quality_bootstrap = _bootstrap_quality(
        pairs, seed=bootstrap_seed, samples=bootstrap_samples
    )
    delta_ci = quality_bootstrap["absolute_delta_95_ci"]
    retention_ci = quality_bootstrap["relative_retention_95_ci"]
    candidate_accuracy = candidate_correct / count
    native_accuracy = native_correct / count
    official_candidate_correct = sum(pair[0] for pair in official_greedy_pairs)
    official_native_correct = sum(pair[1] for pair in official_greedy_pairs)
    official_candidate_accuracy = official_candidate_correct / count
    official_native_accuracy = official_native_correct / count
    official_bootstrap = _bootstrap_quality(
        official_greedy_pairs, seed=bootstrap_seed + 1, samples=bootstrap_samples
    )
    dev_ids = [
        case_id
        for case_id in expected
        if bool(by_id[case_id]["official_standard_100"])
    ]
    final_ids = [case_id for case_id in expected if case_id not in set(dev_ids)]
    if len(cases) == UPSTREAM_CASE_COUNT and (
        len(dev_ids) != 100 or len(final_ids) != UPSTREAM_CASE_COUNT - 100
    ):
        raise ValueError("full HELMET freeze must partition into 100 dev and 129 final cases")

    def blended_prediction(case_id: str, source_weight: float) -> str:
        candidate = indexed[(case_id, "saliency_repaired_kv")]
        target_logits = candidate.get("choice_logits")
        source_logits = candidate.get("source_choice_logits")
        if not isinstance(target_logits, dict) or not isinstance(source_logits, dict):
            raise ValueError("candidate row is missing source/target choice logits")
        blended = blend_choice_logprobs(
            cast(Mapping[str, float], target_logits),
            cast(Mapping[str, float], source_logits),
            source_weight=source_weight,
        )
        return max(blended, key=blended.__getitem__)

    dev_selected: dict[str, Any] | None = None
    if dev_ids and final_ids:
        grid_steps = list(range(101))
        dev_correct_by_step = {
            step: sum(
                blended_prediction(case_id, step / 100.0) == expected[case_id]
                for case_id in dev_ids
            )
            for step in grid_steps
        }
        selected_step = max(
            grid_steps,
            key=lambda step: (
                dev_correct_by_step[step],
                -abs(step - 40),
                -step,
            ),
        )
        selected_weight = selected_step / 100.0
        final_pairs = [
            (
                int(blended_prediction(case_id, selected_weight) == expected[case_id]),
                int(
                    indexed[(case_id, "target_native")].get("prediction")
                    == expected[case_id]
                ),
            )
            for case_id in final_ids
        ]
        final_bootstrap = _bootstrap_quality(
            final_pairs, seed=bootstrap_seed + 2, samples=bootstrap_samples
        )
        final_ci = final_bootstrap["absolute_delta_95_ci"]
        final_retention_ci = final_bootstrap["relative_retention_95_ci"]
        final_candidate_correct = sum(pair[0] for pair in final_pairs)
        final_native_correct = sum(pair[1] for pair in final_pairs)
        final_candidate_accuracy = final_candidate_correct / len(final_pairs)
        final_native_accuracy = final_native_correct / len(final_pairs)
        dev_selected = {
            "protocol": (
                "select one global source-logit weight on HELMET's seeded standard-100 "
                "subset; evaluate once on the disjoint 129-case complement"
            ),
            "weight_grid": {"minimum": 0.0, "maximum": 1.0, "step": 0.01},
            "tie_break": "closest to prior frozen weight 0.4, then lower weight",
            "selected_source_logit_weight": selected_weight,
            "development": {
                "case_count": len(dev_ids),
                "candidate_correct": dev_correct_by_step[selected_step],
                "candidate_accuracy": dev_correct_by_step[selected_step]
                / len(dev_ids),
            },
            "independent_final": {
                "case_count": len(final_ids),
                "native_correct": final_native_correct,
                "native_accuracy": final_native_accuracy,
                "candidate_correct": final_candidate_correct,
                "candidate_accuracy": final_candidate_accuracy,
                "candidate_minus_native": final_candidate_accuracy
                - final_native_accuracy,
                "candidate_minus_native_paired_bootstrap_95_ci": final_ci,
                "quality_retention": (
                    final_candidate_accuracy / final_native_accuracy
                    if final_native_accuracy > 0.0
                    else (1.0 if final_candidate_accuracy == 0.0 else None)
                ),
                "quality_retention_paired_bootstrap_95_ci": final_retention_ci,
                "quality_relative_gate_at_least_95_percent_of_native": (
                    final_candidate_accuracy >= 0.95 * final_native_accuracy
                ),
                "quality_relative_ci_gate_lower_bound_at_least_95_percent": (
                    final_retention_ci[0] >= 0.95
                ),
                "quality_point_gate_candidate_not_more_than_5_points_below_native": (
                    final_candidate_accuracy >= final_native_accuracy - 0.05
                ),
                "quality_ci_gate_lower_bound_not_below_minus_5_points": (
                    final_ci[0] >= -0.05
                ),
            },
        }

    return {
        "schema_version": REPORT_SCHEMA,
        "benchmark": "HELMET LongQA infbench_choice_eng_65326",
        "case_count": count,
        "native": {"correct": native_correct, "accuracy": native_accuracy},
        "candidate": {
            "correct": candidate_correct,
            "accuracy": candidate_accuracy,
        },
        "candidate_minus_native": candidate_accuracy - native_accuracy,
        "candidate_minus_native_paired_bootstrap_95_ci": delta_ci,
        "quality_retention": (
            candidate_accuracy / native_accuracy
            if native_accuracy > 0.0
            else (1.0 if candidate_accuracy == 0.0 else None)
        ),
        "quality_retention_paired_bootstrap_95_ci": retention_ci,
        "quality_relative_gate_at_least_95_percent_of_native": (
            candidate_accuracy >= 0.95 * native_accuracy
        ),
        "quality_relative_ci_gate_lower_bound_at_least_95_percent": (
            retention_ci[0] >= 0.95
        ),
        "quality_point_gate_candidate_not_more_than_5_points_below_native": (
            candidate_accuracy >= native_accuracy - 0.05
        ),
        "quality_ci_gate_lower_bound_not_below_minus_5_points": delta_ci[0] >= -0.05,
        "ttft": {
            "median_candidate_native_ratio": statistics.median(ratios),
            "mean_candidate_native_ratio": statistics.mean(ratios),
            "p95_candidate_native_ratio": _quantile(ratios, 0.95),
            "max_candidate_native_ratio": max(ratios),
            "median_speedup": 1.0 / statistics.median(ratios),
            "fraction_ratio_at_most_half": sum(value <= 0.5 for value in ratios)
            / count,
        },
        "official_10_token_greedy_audit": {
            "native": {
                "correct": official_native_correct,
                "accuracy": official_native_accuracy,
            },
            "candidate": {
                "correct": official_candidate_correct,
                "accuracy": official_candidate_accuracy,
            },
            "candidate_minus_native": official_candidate_accuracy
            - official_native_accuracy,
            "candidate_minus_native_paired_bootstrap_95_ci": official_bootstrap[
                "absolute_delta_95_ci"
            ],
            "quality_retention": (
                official_candidate_accuracy / official_native_accuracy
                if official_native_accuracy > 0.0
                else (1.0 if official_candidate_accuracy == 0.0 else None)
            ),
            "quality_retention_paired_bootstrap_95_ci": official_bootstrap[
                "relative_retention_95_ci"
            ],
            "quality_relative_gate_at_least_95_percent_of_native": (
                official_candidate_accuracy >= 0.95 * official_native_accuracy
            ),
            "quality_relative_ci_gate_lower_bound_at_least_95_percent": (
                official_bootstrap["relative_retention_95_ci"][0] >= 0.95
            ),
            "end_to_end": {
                "median_candidate_native_ratio": statistics.median(
                    end_to_end_ratios
                ),
                "mean_candidate_native_ratio": statistics.mean(end_to_end_ratios),
                "p95_candidate_native_ratio": _quantile(end_to_end_ratios, 0.95),
                "median_speedup": 1.0 / statistics.median(end_to_end_ratios),
            },
        },
        "bootstrap": {"seed": bootstrap_seed, "samples": bootstrap_samples},
        "predeclared_dev_selected_logit_bridge": dev_selected,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze_parser = subparsers.add_parser("freeze")
    freeze_parser.add_argument("--out-dir", type=Path, required=True)
    freeze_parser.add_argument("--upstream-jsonl", type=Path)
    freeze_parser.add_argument("--seed", type=int, default=SEED)
    freeze_parser.add_argument("--shots", type=int, default=SHOTS)
    score_parser = subparsers.add_parser("score")
    score_parser.add_argument("--cases", type=Path, required=True)
    score_parser.add_argument("--artifact", type=Path, required=True)
    score_parser.add_argument("--output", type=Path, required=True)
    score_parser.add_argument("--bootstrap-seed", type=int, default=SEED)
    score_parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "freeze":
        result = freeze(
            out_dir=args.out_dir,
            upstream_jsonl=args.upstream_jsonl,
            seed=args.seed,
            shots=args.shots,
        )
    else:
        artifact = json.loads(args.artifact.read_text(encoding="utf-8"))
        result = score_target_artifact(
            read_jsonl(args.cases),
            artifact,
            cases_sha256=sha256_file(args.cases),
            bootstrap_seed=args.bootstrap_seed,
            bootstrap_samples=args.bootstrap_samples,
        )
        atomic_write_json(args.output, result)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
