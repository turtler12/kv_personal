"""Pinned MuSiQue admission, selection, token, and answer-score helpers."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import string
from typing import Any, Callable


NAMESPACE = "onetriangle-musique-generalization-20261004-v1"
DEV_BYTES = 30_439_728
DEV_SHA256 = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"
DEV_ROWS = 2_417
PROVENANCE_SHA256 = "077e32a595fa81e4be7f2609bab4cca70e048502e4b2d1f10c21dcfc3065adbb"
UPSTREAM_COMMIT_SHA256 = "0be50bb053937a08c9e500cf914cece7cefb2a6da4ca2a3211b3f3b1d224a888"
OFFICIAL_EVALUATOR_SHA256 = "f5fe66ae61dbea5172cba9d428d9924a5811f3457edc945fc1d81369c30e74b7"
OFFICIAL_ANSWER_SHA256 = "10368f619b4d5ef5d83748c05a96c0afd332a14ab5c010740c98d58dfaefe974"
SOURCE_MODEL_ID = "Qwen/Qwen3-8B"
SOURCE_MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TARGET_MODEL_ID = "Qwen/Qwen3-32B"
TARGET_MODEL_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
TOKENIZER_VOCAB_SHA256 = "6e949d8fec10c504f4207a43cdeac7d7961f7fd9894d256f14a8153bb5479b63"
MAPPER_SHA256 = "f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c"
SESSION_CAP = 16_384
RESPONSE_BUDGET = 4_096
SELECTION_BY_HOP = {2: 22, 3: 21, 4: 21}
TEMPERATURE = 0.6
TOP_P = 0.95
TOP_K = 20
PREFIX_INSTRUCTION = (
    "The following passages may include irrelevant material. Read and cache every "
    "passage so you can answer a question that will be provided later."
)
SUFFIX_TEMPLATE = "Question: {question}\nGive only a concise final answer."

# Frozen before any model request.
EXPECTED_SELECTION_FILE_SHA256 = (
    "a93271cfc58e4b83ed354c84b9535fb4f1f4b11f528f617f51f5c8a488702dfa"
)
EXPECTED_SELECTION_SEMANTIC_SHA256 = (
    "bcfa22ab6042fcf2f2a313e5aa6f4ef1249f792c9e3af20960c8a2e8162b441d"
)
EXPECTED_RECEIPT_SHA256 = (
    "be97df96a571e49234a8314f4e338e6990c89842e9a494ebc091cb6184724e3c"
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def token_ids_sha256(token_ids: list[int]) -> str:
    return sha256_bytes(json.dumps(token_ids, separators=(",", ":")).encode("ascii"))


def file_metadata(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {"path": str(path), "bytes": len(payload), "sha256": sha256_bytes(payload)}


def validate_file(path: Path, *, size: int | None, sha256: str) -> dict[str, Any]:
    metadata = file_metadata(path)
    if (size is not None and metadata["bytes"] != size) or metadata["sha256"] != sha256:
        raise AssertionError(f"pinned MuSiQue file mismatch: {path.name}")
    return metadata


def load_dev(path: Path) -> list[dict[str, Any]]:
    validate_file(path, size=DEV_BYTES, sha256=DEV_SHA256)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != DEV_ROWS:
        raise AssertionError("pinned MuSiQue dev row count changed")
    return rows


def render_context(row: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    blocks = [PREFIX_INSTRUCTION]
    audit = []
    for order, paragraph in enumerate(row["paragraphs"], start=1):
        idx = paragraph["idx"]
        title = paragraph["title"]
        text = paragraph["paragraph_text"]
        block = f"Passage {order}\nIndex: {idx}\nTitle: {title}\nText: {text}"
        blocks.append(block)
        audit.append(
            {
                "order": order,
                "idx": idx,
                "idx_sha256": sha256_bytes(str(idx).encode()),
                "title_sha256": sha256_bytes(title.encode()),
                "paragraph_text_sha256": sha256_bytes(text.encode()),
            }
        )
    return "\n\n".join(blocks), audit


def build_query(question: str) -> str:
    return SUFFIX_TEMPLATE.format(question=question)


def prefix_wire(context: str) -> str:
    return f"<|im_start|>user\n{context}"


def thinking_suffix_wire(query: str) -> str:
    return f"\n\n{query}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def token_record(tokenize: Callable[[str], list[int]], text: str) -> dict[str, Any]:
    ids = list(tokenize(text))
    return {"token_ids": ids, "tokens": len(ids), "token_sha256": token_ids_sha256(ids)}


def generation_seed(case_id: str) -> int:
    digest = hashlib.sha256(
        "\x00".join((NAMESPACE, "generation", case_id)).encode()
    ).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def selection_rank(case_id: str) -> str:
    return sha256_bytes("\x00".join((NAMESPACE, case_id)).encode())


def validate_schema(row: dict[str, Any]) -> tuple[int | None, list[str]]:
    reasons = []
    case_id = row.get("id")
    if not isinstance(case_id, str) or not case_id:
        reasons.append("invalid_id")
    if row.get("answerable") is not True:
        reasons.append("answerable_not_true")
    question = row.get("question")
    if not isinstance(question, str) or not question.strip():
        reasons.append("invalid_question")
    decomposition = row.get("question_decomposition")
    hops = len(decomposition) if isinstance(decomposition, list) else None
    if hops not in SELECTION_BY_HOP:
        reasons.append("invalid_hop_count")
    paragraphs = row.get("paragraphs")
    if not isinstance(paragraphs, list) or not paragraphs:
        reasons.append("invalid_paragraph_list")
    else:
        indices = []
        for paragraph in paragraphs:
            if not isinstance(paragraph, dict):
                reasons.append("invalid_paragraph")
                continue
            idx = paragraph.get("idx")
            title = paragraph.get("title")
            text = paragraph.get("paragraph_text")
            if isinstance(idx, bool) or not isinstance(idx, int):
                reasons.append("invalid_paragraph_idx")
            else:
                indices.append(idx)
            if not isinstance(title, str) or not title.strip():
                reasons.append("invalid_paragraph_title")
            if not isinstance(text, str) or not text.strip():
                reasons.append("invalid_paragraph_text")
        if len(indices) != len(set(indices)):
            reasons.append("duplicate_paragraph_idx")
    answer = row.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        reasons.append("invalid_answer")
    aliases = row.get("answer_aliases")
    if not isinstance(aliases, list) or not all(
        isinstance(alias, str) and alias.strip() for alias in aliases
    ):
        reasons.append("invalid_answer_aliases")
    return hops, sorted(set(reasons))


def selection_semantic_sha256(document: dict[str, Any]) -> str:
    content = {
        key: document[key]
        for key in ("schema", "provenance", "policy", "eligibility", "cases")
    }
    return sha256_bytes(canonical_json(content).encode())


def freeze_selection(
    rows: list[dict[str, Any]],
    tokenize: Callable[[str], list[int]],
    *,
    source_metadata: dict[str, Any],
    provenance_metadata: dict[str, Any],
    scorer_metadata: dict[str, Any],
    tokenizer_metadata: dict[str, Any],
    close_think_token_id: int,
) -> dict[str, Any]:
    ids = [row.get("id") for row in rows]
    if len(ids) != len(set(ids)):
        raise AssertionError("MuSiQue dev IDs are not unique")
    eligibility = []
    candidates: dict[int, list[dict[str, Any]]] = {2: [], 3: [], 4: []}
    rows_by_id = {row.get("id"): row for row in rows}
    for row in rows:
        hops, reasons = validate_schema(row)
        case_id = str(row.get("id") or "")
        record: dict[str, Any] = {
            "id": case_id,
            "hop_count": hops,
            "selection_rank": selection_rank(case_id),
            "schema_exclusion_reasons": reasons,
        }
        if not reasons:
            context, paragraph_audit = render_context(row)
            query = build_query(row["question"])
            prefix = token_record(tokenize, prefix_wire(context))
            question = token_record(tokenize, row["question"])
            query_record = token_record(tokenize, query)
            suffix = token_record(tokenize, thinking_suffix_wire(query))
            runtime_tokens = prefix["tokens"] + suffix["tokens"] + RESPONSE_BUDGET
            if runtime_tokens > SESSION_CAP:
                reasons.append("session_exceeds_16384")
            record.update(
                {
                    "context_sha256": sha256_bytes(context.encode()),
                    "paragraph_audit": paragraph_audit,
                    "prefix_tokens": prefix["tokens"],
                    "prefix_token_sha256": prefix["token_sha256"],
                    "question_tokens": question["tokens"],
                    "question_token_sha256": question["token_sha256"],
                    "query_tokens": query_record["tokens"],
                    "query_token_sha256": query_record["token_sha256"],
                    "suffix_tokens": suffix["tokens"],
                    "suffix_token_sha256": suffix["token_sha256"],
                    "runtime_tokens": runtime_tokens,
                }
            )
        record["exclusion_reasons"] = list(reasons)
        record["eligible"] = not reasons
        eligibility.append(record)
        if not reasons:
            candidates[hops].append(record)

    selected_ids = set()
    for hops, count in SELECTION_BY_HOP.items():
        ranked = sorted(candidates[hops], key=lambda item: item["selection_rank"])
        if len(ranked) < count:
            raise AssertionError(f"insufficient eligible {hops}-hop MuSiQue rows")
        selected_ids.update(item["id"] for item in ranked[:count])
    for record in eligibility:
        record["selected"] = record["id"] in selected_ids

    cases = []
    for hops in sorted(SELECTION_BY_HOP):
        selected = sorted(
            (item for item in candidates[hops] if item["id"] in selected_ids),
            key=lambda item: item["selection_rank"],
        )
        for hop_rank, record in enumerate(selected, start=1):
            row = rows_by_id[record["id"]]
            context, paragraph_audit = render_context(row)
            query = build_query(row["question"])
            prefix = token_record(tokenize, prefix_wire(context))
            question = token_record(tokenize, row["question"])
            query_record = token_record(tokenize, query)
            suffix = token_record(tokenize, thinking_suffix_wire(query))
            cases.append(
                {
                    "id": row["id"],
                    "hop_count": hops,
                    "hop_rank": hop_rank,
                    "selection_rank": record["selection_rank"],
                    "context": context,
                    "context_sha256": sha256_bytes(context.encode()),
                    "paragraphs": [
                        {key: paragraph[key] for key in ("idx", "title", "paragraph_text")}
                        for paragraph in row["paragraphs"]
                    ],
                    "paragraph_audit": paragraph_audit,
                    "question": row["question"],
                    "query": query,
                    "answer": row["answer"],
                    "answer_aliases": row["answer_aliases"],
                    "prefix_token_ids": prefix["token_ids"],
                    "prefix_tokens": prefix["tokens"],
                    "prefix_token_sha256": prefix["token_sha256"],
                    "question_token_ids": question["token_ids"],
                    "question_tokens": question["tokens"],
                    "question_token_sha256": question["token_sha256"],
                    "query_token_ids": query_record["token_ids"],
                    "query_tokens": query_record["tokens"],
                    "query_token_sha256": query_record["token_sha256"],
                    "suffix_token_ids": suffix["token_ids"],
                    "suffix_tokens": suffix["tokens"],
                    "suffix_token_sha256": suffix["token_sha256"],
                    "runtime_tokens": prefix["tokens"] + suffix["tokens"] + RESPONSE_BUDGET,
                    "generation_seed": generation_seed(row["id"]),
                }
            )
    document = {
        "status": "frozen",
        "schema": "onetriangle.musique-selection.v1",
        "provenance": {
            "namespace": NAMESPACE,
            "source": source_metadata,
            "acquisition_provenance": provenance_metadata,
            "official_scorer": scorer_metadata,
            "source_model_id": SOURCE_MODEL_ID,
            "source_model_revision": SOURCE_MODEL_REVISION,
            "target_model_id": TARGET_MODEL_ID,
            "target_model_revision": TARGET_MODEL_REVISION,
            "mapper_sha256": MAPPER_SHA256,
            "tokenizer": tokenizer_metadata,
            "sealed_test_members_opened": False,
            "model_outcomes_accessed": False,
        },
        "policy": {
            "prefix_instruction": PREFIX_INSTRUCTION,
            "suffix_template": SUFFIX_TEMPLATE,
            "session_cap": SESSION_CAP,
            "response_budget": RESPONSE_BUDGET,
            "selection_by_hop": {str(key): value for key, value in SELECTION_BY_HOP.items()},
            "selection_rank": "sha256(namespace NUL id)",
            "generation_seed": "big-endian first 8 SHA-256 bytes of namespace NUL generation NUL id, masked to 63 bits",
            "thinking": True,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "top_k": TOP_K,
            "close_think_token_id": close_think_token_id,
            "context_truncation": False,
        },
        "eligibility": eligibility,
        "cases": cases,
    }
    document["selection_semantic_sha256"] = selection_semantic_sha256(document)
    return document


def validate_selection(
    document: dict[str, Any],
    tokenize: Callable[[str], list[int]] | None = None,
    *,
    expected_semantic_sha256: str | None = None,
) -> None:
    if document.get("schema") != "onetriangle.musique-selection.v1" or document.get("status") != "frozen":
        raise AssertionError("MuSiQue selection is not frozen v1")
    if len(document["eligibility"]) != DEV_ROWS or len(document["cases"]) != 64:
        raise AssertionError("MuSiQue frozen coverage changed")
    counts = Counter(case["hop_count"] for case in document["cases"])
    if counts != Counter(SELECTION_BY_HOP):
        raise AssertionError("MuSiQue hop strata changed")
    selected = {item["id"] for item in document["eligibility"] if item["selected"]}
    if selected != {case["id"] for case in document["cases"]}:
        raise AssertionError("MuSiQue selected identities changed")
    for case in document["cases"]:
        context, paragraph_audit = render_context({"paragraphs": case["paragraphs"]})
        if context != case["context"] or paragraph_audit != case["paragraph_audit"]:
            raise AssertionError("MuSiQue rendered context changed")
        if case["query"] != build_query(case["question"]):
            raise AssertionError("MuSiQue query layout changed")
        if case["generation_seed"] != generation_seed(case["id"]):
            raise AssertionError("MuSiQue generation seed changed")
        for prefix, wire in (
            ("prefix", prefix_wire(context)),
            ("question", case["question"]),
            ("query", case["query"]),
            ("suffix", thinking_suffix_wire(case["query"])),
        ):
            ids = case[f"{prefix}_token_ids"]
            if case[f"{prefix}_tokens"] != len(ids):
                raise AssertionError(f"MuSiQue {prefix} token count changed")
            if case[f"{prefix}_token_sha256"] != token_ids_sha256(ids):
                raise AssertionError(f"MuSiQue {prefix} token hash changed")
            if tokenize and ids != list(tokenize(wire)):
                raise AssertionError(f"MuSiQue {prefix} token IDs changed")
        runtime = case["prefix_tokens"] + case["suffix_tokens"] + RESPONSE_BUDGET
        if case["runtime_tokens"] != runtime or runtime > SESSION_CAP:
            raise AssertionError("MuSiQue runtime admission changed")
    observed = selection_semantic_sha256(document)
    if document.get("selection_semantic_sha256") != observed:
        raise AssertionError("MuSiQue selection semantic digest changed")
    if expected_semantic_sha256 is not None and observed != expected_semantic_sha256:
        raise AssertionError("MuSiQue selection differs from expected receipt")


def validate_receipt(selection_path: Path, receipt_path: Path) -> dict[str, Any]:
    if EXPECTED_SELECTION_FILE_SHA256.startswith("PENDING"):
        raise AssertionError("MuSiQue expected receipt is not frozen")
    if file_metadata(selection_path)["sha256"] != EXPECTED_SELECTION_FILE_SHA256:
        raise AssertionError("MuSiQue selection file hash changed")
    if file_metadata(receipt_path)["sha256"] != EXPECTED_RECEIPT_SHA256:
        raise AssertionError("MuSiQue receipt file hash changed")
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("selection_file_sha256") != EXPECTED_SELECTION_FILE_SHA256:
        raise AssertionError("MuSiQue receipt selection hash changed")
    if receipt.get("selection_semantic_sha256") != EXPECTED_SELECTION_SEMANTIC_SHA256:
        raise AssertionError("MuSiQue receipt semantic hash changed")
    return receipt


def normalize_answer(text: str) -> str:
    lowered = text.lower()
    no_punctuation = "".join(char for char in lowered if char not in set(string.punctuation))
    no_articles = re.sub(r"\b(a|an|the)\b", " ", no_punctuation)
    return " ".join(no_articles.split())


def answer_score(prediction: str, references: list[str]) -> dict[str, Any]:
    def f1(reference: str) -> float:
        predicted = normalize_answer(prediction).split()
        gold = normalize_answer(reference).split()
        if not predicted or not gold:
            return float(predicted == gold)
        same = sum((Counter(predicted) & Counter(gold)).values())
        if same == 0:
            return 0.0
        precision, recall = same / len(predicted), same / len(gold)
        return 2 * precision * recall / (precision + recall)

    scores = [{"reference": reference, "f1": f1(reference), "em": float(normalize_answer(prediction) == normalize_answer(reference))} for reference in references]
    return {
        "f1": max(item["f1"] for item in scores),
        "em": max(item["em"] for item in scores),
        "reference_scores": scores,
    }
