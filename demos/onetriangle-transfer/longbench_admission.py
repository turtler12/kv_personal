"""Exact data-only admission census for the pinned LongBench-v2 population."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any


DATASET_ID = "THUDM/LongBench-v2"
DATASET_REVISION = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
SOURCE_URL = (
    "https://huggingface.co/datasets/THUDM/LongBench-v2/resolve/"
    f"{DATASET_REVISION}/data.json"
)
RAW_BYTES = 465_490_535
RAW_SHA256 = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
EXPECTED_ROWS = 503
TOKENIZER_ID = "Qwen/Qwen3-8B"
TOKENIZER_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
CURRENT_CONTEXT_LIMIT = 12_000
CURRENT_SESSION_LIMIT = 16_384
ALTERNATIVE_SESSION_LIMIT = 32_768
TOKENIZATION_SENTINEL = ALTERNATIVE_SESSION_LIMIT + 1
RESPONSE_BUDGET = 1_024
CHOICES = "ABCD"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def token_ids_sha256(token_ids: list[int]) -> str:
    return sha256_bytes(json.dumps(token_ids, separators=(",", ":")).encode("ascii"))


def file_metadata(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return {"path": str(path), "bytes": size, "sha256": digest.hexdigest()}


def validate_raw_source(path: Path) -> dict[str, Any]:
    metadata = file_metadata(path)
    if metadata["bytes"] != RAW_BYTES or metadata["sha256"] != RAW_SHA256:
        raise AssertionError(f"pinned LongBench-v2 source mismatch: {metadata}")
    return metadata


def canonical_prefix(context: str) -> str:
    return f"<|im_start|>user\n{context}"


def build_query(row: dict[str, Any]) -> str:
    choices = [str(row[f"choice_{letter}"]).strip() for letter in CHOICES]
    return (
        "You are answering a LongBench v2 multiple-choice task. "
        "Choose exactly one option. Return only A, B, C, or D.\n\n"
        f"Question:\n{str(row['question']).strip()}\n\n"
        f"A. {choices[0]}\nB. {choices[1]}\n"
        f"C. {choices[2]}\nD. {choices[3]}\n\nAnswer:"
    )


def closed_suffix(query: str) -> str:
    return (
        f"\n\n{query}<|im_end|>\n<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    )


def _required_text(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"LongBench-v2 row has invalid {key!r}")
    return value


def validate_row(row: dict[str, Any]) -> None:
    for key in (
        "_id",
        "domain",
        "sub_domain",
        "difficulty",
        "length",
        "context",
        "question",
        "choice_A",
        "choice_B",
        "choice_C",
        "choice_D",
    ):
        _required_text(row, key)
    if row.get("answer") not in CHOICES:
        raise ValueError("LongBench-v2 answer must be one of A/B/C/D")


def token_bucket(prefix_tokens: int) -> str:
    if prefix_tokens <= 4_096:
        return "00000-04096"
    if prefix_tokens <= 8_192:
        return "04097-08192"
    if prefix_tokens <= 12_000:
        return "08193-12000"
    if prefix_tokens <= 16_384:
        return "12001-16384"
    if prefix_tokens <= 32_768:
        return "16385-32768"
    return "32769-plus"


def admit_row(
    row: dict[str, Any],
    tokenizer: Any,
    prefix_ids: list[int] | None,
    prefix_tokens_lower_bound: int | None = None,
) -> dict[str, Any]:
    validate_row(row)
    context = row["context"]
    query = build_query(row)
    query_ids = list(tokenizer.encode(query, add_special_tokens=False))
    suffix_ids = list(tokenizer.encode(closed_suffix(query), add_special_tokens=False))
    prefix_count_exact = prefix_ids is not None and len(prefix_ids) < TOKENIZATION_SENTINEL
    if prefix_count_exact:
        prefix_tokens = len(prefix_ids)
        lower_bound = None
    else:
        prefix_tokens = None
        lower_bound = max(prefix_tokens_lower_bound or 0, TOKENIZATION_SENTINEL)
    admission_prefix_tokens = prefix_tokens if prefix_tokens is not None else lower_bound
    full_session_tokens = admission_prefix_tokens + len(suffix_ids) + RESPONSE_BUDGET

    current_reasons = []
    if admission_prefix_tokens > CURRENT_CONTEXT_LIMIT:
        current_reasons.append("context_exceeds_12000_token_selection_cap")
    if full_session_tokens > CURRENT_SESSION_LIMIT:
        current_reasons.append("closed_suffix_and_response_exceed_16384_session_cap")
    alternative_reasons = []
    if full_session_tokens > ALTERNATIVE_SESSION_LIMIT:
        alternative_reasons.append("closed_suffix_and_response_exceed_32768_session_cap")

    return {
        "id": row["_id"],
        "domain": row["domain"],
        "sub_domain": row["sub_domain"],
        "difficulty": row["difficulty"],
        "upstream_length": row["length"],
        "answer": row["answer"],
        "answer_used_for_admission": False,
        "source_row_sha256": sha256_bytes(canonical_json(row).encode()),
        "context_sha256": sha256_bytes(context.encode()),
        "question_sha256": sha256_bytes(row["question"].encode()),
        "options_sha256": {
            letter: sha256_bytes(row[f"choice_{letter}"].encode()) for letter in CHOICES
        },
        "query_sha256": sha256_bytes(query.encode()),
        "prefix_tokens": prefix_tokens,
        "prefix_tokens_exact": prefix_count_exact,
        "prefix_tokens_lower_bound": lower_bound,
        "prefix_token_sha256": (
            token_ids_sha256(prefix_ids) if prefix_count_exact else None
        ),
        "query_tokens": len(query_ids),
        "query_token_sha256": token_ids_sha256(query_ids),
        "closed_suffix_tokens": len(suffix_ids),
        "closed_suffix_token_sha256": token_ids_sha256(suffix_ids),
        "response_budget": RESPONSE_BUDGET,
        "full_session_tokens": full_session_tokens if prefix_count_exact else None,
        "full_session_tokens_exact": prefix_count_exact,
        "full_session_tokens_lower_bound": (
            None if prefix_count_exact else full_session_tokens
        ),
        "prefix_token_bucket": token_bucket(admission_prefix_tokens),
        "current_16384": {
            "eligible": not current_reasons,
            "exclusion_reasons": current_reasons,
        },
        "alternative_32768": {
            "eligible": not alternative_reasons,
            "exclusion_reasons": alternative_reasons,
        },
    }


def _counts(records: list[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(str(record[key]) for record in records).items()))


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    current = [record for record in records if record["current_16384"]["eligible"]]
    alternative = [record for record in records if record["alternative_32768"]["eligible"]]
    return {
        "population": len(records),
        "current_16384": {
            "eligible": len(current),
            "excluded": len(records) - len(current),
            "eligible_by_domain": _counts(current, "domain"),
            "eligible_by_upstream_length": _counts(current, "upstream_length"),
            "eligible_by_prefix_token_bucket": _counts(current, "prefix_token_bucket"),
            "exclusion_reasons": dict(
                sorted(
                    Counter(
                        reason
                        for record in records
                        for reason in record["current_16384"]["exclusion_reasons"]
                    ).items()
                )
            ),
        },
        "alternative_32768": {
            "eligible": len(alternative),
            "excluded": len(records) - len(alternative),
            "eligible_by_domain": _counts(alternative, "domain"),
            "eligible_by_upstream_length": _counts(alternative, "upstream_length"),
            "eligible_by_prefix_token_bucket": _counts(alternative, "prefix_token_bucket"),
            "exclusion_reasons": dict(
                sorted(
                    Counter(
                        reason
                        for record in records
                        for reason in record["alternative_32768"]["exclusion_reasons"]
                    ).items()
                )
            ),
        },
        "all_by_domain": _counts(records, "domain"),
        "all_by_upstream_length": _counts(records, "upstream_length"),
        "all_by_prefix_token_bucket": _counts(records, "prefix_token_bucket"),
        "exact_prefix_token_range": [
            min(record["prefix_tokens"] for record in records if record["prefix_tokens_exact"]),
            max(record["prefix_tokens"] for record in records if record["prefix_tokens_exact"]),
        ],
        "prefix_counts_at_sentinel": sum(
            not record["prefix_tokens_exact"] for record in records
        ),
        "closed_suffix_token_range": [
            min(record["closed_suffix_tokens"] for record in records),
            max(record["closed_suffix_tokens"] for record in records),
        ],
        "exact_full_session_token_range": [
            min(record["full_session_tokens"] for record in records if record["full_session_tokens_exact"]),
            max(record["full_session_tokens"] for record in records if record["full_session_tokens_exact"]),
        ],
        "maximum_excluded_prefix_token_lower_bound": max(
            record["prefix_tokens_lower_bound"] or 0 for record in records
        ),
    }


def run(raw_path: Path, output_dir: Path, tokenizer_cache: str | None) -> dict[str, Any]:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    raw_metadata = validate_raw_source(raw_path)
    rows = json.loads(raw_path.read_text())
    if not isinstance(rows, list) or len(rows) != EXPECTED_ROWS:
        raise AssertionError(f"expected exactly {EXPECTED_ROWS} LongBench-v2 rows")
    ids = [row.get("_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise AssertionError("LongBench-v2 row IDs are not unique")

    snapshot = snapshot_download(
        TOKENIZER_ID,
        revision=TOKENIZER_REVISION,
        cache_dir=tokenizer_cache,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    tokenizer.model_max_length = 10**12
    vocab_sha256 = sha256_bytes(
        canonical_json(sorted(tokenizer.get_vocab().items())).encode()
    )
    records = []
    pre_tokenizer = tokenizer.backend_tokenizer.pre_tokenizer
    for row in rows:
        prefix = canonical_prefix(row["context"])
        pretoken_count = len(pre_tokenizer.pre_tokenize_str(prefix))
        if pretoken_count > ALTERNATIVE_SESSION_LIMIT:
            records.append(
                admit_row(
                    row,
                    tokenizer,
                    None,
                    prefix_tokens_lower_bound=pretoken_count,
                )
            )
            continue
        prefix_ids = tokenizer.encode(
            prefix,
            add_special_tokens=False,
            truncation=True,
            max_length=TOKENIZATION_SENTINEL,
        )
        records.append(
            admit_row(
                row,
                tokenizer,
                list(prefix_ids) if len(prefix_ids) < TOKENIZATION_SENTINEL else None,
                prefix_tokens_lower_bound=len(prefix_ids),
            )
        )
    summary = summarize(records)
    if summary["population"] != EXPECTED_ROWS:
        raise AssertionError("LongBench-v2 admission lost rows")

    output_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "schema": "onetriangle.longbench-v2-provenance.v1",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "source_url": SOURCE_URL,
        "raw": raw_metadata,
        "rows": EXPECTED_ROWS,
        "raw_field_contract": [
            "context",
            "question",
            "choice_A",
            "choice_B",
            "choice_C",
            "choice_D",
            "answer",
        ],
        "tokenizer_id": TOKENIZER_ID,
        "tokenizer_revision": TOKENIZER_REVISION,
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_vocab_sha256": vocab_sha256,
        "answer_used_for_admission": False,
        "test_or_model_outcomes_used_for_admission": False,
    }
    admission = {
        "schema": "onetriangle.longbench-v2-admission.v1",
        "status": "complete",
        "constraints": {
            "current_context_selection_cap": CURRENT_CONTEXT_LIMIT,
            "current_session_cap": CURRENT_SESSION_LIMIT,
            "alternative_session_cap": ALTERNATIVE_SESSION_LIMIT,
            "response_budget": RESPONSE_BUDGET,
            "eligible_context_truncation": False,
            "admission_tokenization_sentinel": TOKENIZATION_SENTINEL,
            "sentinel_semantics": (
                "Counts at 32769 are lower bounds for already-proven 32K exclusions; "
                "the tokenizer's own pre-tokenizer supplies stronger lower bounds for "
                "very large rows; all potentially eligible rows retain exact complete-prefix counts."
            ),
            "prefix_wire": "<|im_start|>user\\n{context}",
            "suffix_layout": "question/options instruction, close user turn, open assistant, close thinking",
            "alternative_32768_has_no_separate_12000_context_selection_cap": True,
        },
        "summary": summary,
        "records": records,
    }
    (output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (output_dir / "admission.json").write_text(json.dumps(admission, indent=2) + "\n")
    return {"provenance": provenance, "admission": admission}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-cache")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    result = run(arguments.raw, arguments.output_dir, arguments.tokenizer_cache)
    print(json.dumps(result["admission"]["summary"], indent=2))
