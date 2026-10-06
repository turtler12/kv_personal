"""Pinned QASPER admission, rendering, selection, and Answer F1 helpers."""

from __future__ import annotations

from collections import Counter
from itertools import zip_longest
import hashlib
import json
from pathlib import Path
import re
import string
from typing import Any, Callable


DATASET_ID = "allenai/qasper"
DATASET_REVISION = "35ded0cc92de9bcb308bf5aa504d05a4c00e0c24"
OFFICIAL_SCORER_REVISION = "afd0fb96bf78ce8cd8157639c6f6a6995e4f9089"
OFFICIAL_SCORER_URL = (
    "https://github.com/allenai/qasper-led-baseline/blob/"
    f"{OFFICIAL_SCORER_REVISION}/scripts/evaluator.py"
)
SOURCE_MODEL_ID = "Qwen/Qwen3-8B"
SOURCE_MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TARGET_MODEL_ID = "Qwen/Qwen3-32B"
TARGET_MODEL_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
MAPPER_SHA256 = "f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c"
DEFAULT_PAPERS = 16
DEFAULT_QUESTIONS_PER_PAPER = 2
DEFAULT_MAX_CONTEXT_TOKENS = 12_000
DEFAULT_RESPONSE_BUDGET = 1_024
DEFAULT_RUNTIME_TOKEN_CAP = 16_384
SELECTION_NAMESPACE = "onetriangle-qasper-generalization-20261004-v2"

TRAIN_PIN = {
    "split": "train",
    "rows": 888,
    "bytes": 14_374_787,
    "sha256": "6530eb46c6768883502c6c379469e2529589a5c19e0c6dc01e8a0b632b906007",
    "source_url": (
        "https://huggingface.co/datasets/allenai/qasper/resolve/"
        f"{DATASET_REVISION}/qasper/train-00000-of-00001.parquet"
    ),
}
VALIDATION_PIN = {
    "split": "validation",
    "rows": 281,
    "bytes": 4_749_368,
    "sha256": "079fa59f523d1b4c7d441496e00fb4d40eed1103f691d2f7c5b548b3e71719e2",
    "source_url": (
        "https://huggingface.co/datasets/allenai/qasper/resolve/"
        f"{DATASET_REVISION}/qasper/validation-00000-of-00001.parquet"
    ),
}
SCORER_PIN = {
    "revision": OFFICIAL_SCORER_REVISION,
    "bytes": 6_345,
    "sha256": "781aba7cd8e524bef4f0a1b4bf3504e5b02cb1d8d5bf32a8f0a89dfa83e86bfe",
    "source_url": OFFICIAL_SCORER_URL,
}

# Frozen before any model outcome was generated.
EXPECTED_SELECTION_SEMANTIC_SHA256 = (
    "88909b717f58e2652a3ec9a811c00ea9cadd0d1e0b0010ec802cbb6441ae875a"
)
EXPECTED_SELECTION_FILE_SHA256 = (
    "05a6fe4d96d69721cff9ddb3d2c808e309374abed854b8eec535633700b84d92"
)
EXPECTED_RECEIPT_FILE_SHA256 = (
    "c1a85ff46aa0d53e80bc228cefd0fb8e3d4ba2b35e8085e15899bdde14012ec0"
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def token_ids_sha256(token_ids: list[int]) -> str:
    return sha256_bytes(
        json.dumps(token_ids, separators=(",", ":")).encode("ascii")
    )


def file_metadata(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(payload),
        "sha256": sha256_bytes(payload),
    }


def validate_exact_file(path: Path, pin: dict[str, Any]) -> dict[str, Any]:
    metadata = file_metadata(path)
    for key in ("bytes", "sha256"):
        if metadata[key] != pin[key]:
            raise AssertionError(
                f"pinned file mismatch for {path.name}: {key}={metadata[key]!r}"
            )
    return {**metadata, **pin}


def validate_parquet_source(path: Path, pin: dict[str, Any]) -> dict[str, Any]:
    import pyarrow.parquet as parquet

    if "test" in path.name.lower():
        raise ValueError("QASPER test split access is forbidden")
    metadata = validate_exact_file(path, pin)
    rows = parquet.ParquetFile(path).metadata.num_rows
    if rows != pin["rows"]:
        raise AssertionError(
            f"pinned parquet row count mismatch for {path.name}: {rows}"
        )
    return metadata


def load_validated_split(path: Path, pin: dict[str, Any]) -> list[dict[str, Any]]:
    import pyarrow.parquet as parquet

    validate_parquet_source(path, pin)
    rows = parquet.read_table(path).to_pylist()
    if len(rows) != pin["rows"]:
        raise AssertionError("QASPER row count changed during load")
    return rows


def render_complete_paper(paper: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Render every available paper field except QAs in deterministic source order."""
    title = str(paper.get("title") or "").strip()
    abstract = str(paper.get("abstract") or "").strip()
    full_text = paper.get("full_text") or {}
    section_names = full_text.get("section_name") or []
    paragraph_groups = full_text.get("paragraphs") or []
    if len(section_names) != len(paragraph_groups):
        raise ValueError("QASPER full_text section and paragraph lengths differ")

    blocks = [f"Title:\n{title}", f"Abstract:\n{abstract}"]
    nonempty_paragraphs = 0
    for index, (raw_name, raw_paragraphs) in enumerate(
        zip(section_names, paragraph_groups, strict=True), start=1
    ):
        name = str(raw_name or "").strip()
        paragraphs = [
            str(paragraph).strip()
            for paragraph in (raw_paragraphs or [])
            if str(paragraph).strip()
        ]
        nonempty_paragraphs += len(paragraphs)
        section = [f"Section {index}: {name}" if name else f"Section {index}:"]
        section.extend(paragraphs)
        blocks.append("\n\n".join(section))

    figures = paper.get("figures_and_tables") or {}
    files = figures.get("file") or []
    captions = figures.get("caption") or []
    figure_records = []
    for index, (raw_file, raw_caption) in enumerate(
        zip_longest(files, captions, fillvalue=""), start=1
    ):
        figure_records.append(
            "\n".join(
                (
                    f"Figure/table record {index}:",
                    f"File: {str(raw_file or '').strip()}",
                    f"Caption: {str(raw_caption or '').strip()}",
                )
            )
        )
    if figure_records:
        blocks.append("Figures and tables:\n\n" + "\n\n".join(figure_records))

    context = "\n\n".join(blocks).strip()
    missing_fields = []
    if not title:
        missing_fields.append("title")
    if not abstract:
        missing_fields.append("abstract")
    if not section_names:
        missing_fields.append("full_text.sections")
    if nonempty_paragraphs == 0:
        missing_fields.append("full_text.paragraphs")
    if len(files) != len(captions):
        missing_fields.append("figures_and_tables.file_caption_alignment")
    audit = {
        "title_present": bool(title),
        "abstract_present": bool(abstract),
        "section_count": len(section_names),
        "nonempty_paragraph_count": nonempty_paragraphs,
        "figure_table_file_count": len(files),
        "figure_table_caption_count": len(captions),
        "figure_table_record_count": len(figure_records),
        "missing_fields": missing_fields,
    }
    return context, audit


def render_paper_context(paper: dict[str, Any]) -> str:
    return render_complete_paper(paper)[0]


def paper_questions(paper: dict[str, Any]) -> list[dict[str, Any]]:
    qas = paper.get("qas") or {}
    values = [qas.get(key) or [] for key in ("question", "question_id", "answers")]
    if len({len(value) for value in values}) != 1:
        raise ValueError("QASPER question fields are not aligned")
    return [
        {
            "question": str(question).strip(),
            "question_id": str(question_id),
            "answers": answers,
        }
        for question, question_id, answers in zip(*values, strict=True)
    ]


def official_answer_references(answers: dict[str, Any]) -> list[dict[str, str]]:
    """Match the answer precedence in the pinned official QASPER evaluator."""
    references = []
    for answer in answers.get("answer") or []:
        if answer.get("unanswerable"):
            text, answer_type = "Unanswerable", "none"
        elif answer.get("extractive_spans"):
            text = ", ".join(str(span) for span in answer["extractive_spans"])
            answer_type = "extractive"
        elif answer.get("free_form_answer"):
            text = str(answer["free_form_answer"])
            answer_type = "abstractive"
        elif answer.get("yes_no") is True:
            text, answer_type = "Yes", "boolean"
        elif answer.get("yes_no") is not None:
            text, answer_type = "No", "boolean"
        else:
            raise ValueError("QASPER annotation does not contain an answer")
        references.append({"text": text, "type": answer_type})
    if not references:
        raise ValueError("QASPER question has no answer references")
    return references


def normalize_answer(text: str) -> str:
    lowered = text.lower()
    without_punctuation = "".join(
        character for character in lowered if character not in set(string.punctuation)
    )
    without_articles = re.sub(r"\b(a|an|the)\b", " ", without_punctuation)
    return " ".join(without_articles.split())


def token_f1_score(prediction: str, reference: str) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    reference_tokens = normalize_answer(reference).split()
    common = Counter(prediction_tokens) & Counter(reference_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(prediction_tokens)
    recall = same / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def score_prediction(
    prediction: str, references: list[dict[str, str]]
) -> dict[str, Any]:
    if not references:
        raise ValueError("at least one answer reference is required")
    scored = [
        {
            **reference,
            "f1": token_f1_score(prediction, reference["text"]),
            "exact": normalize_answer(prediction)
            == normalize_answer(reference["text"]),
        }
        for reference in references
    ]
    best_index = max(range(len(scored)), key=lambda index: scored[index]["f1"])
    best = scored[best_index]
    return {
        "answer_f1": best["f1"],
        "normalized_exact": any(item["exact"] for item in scored),
        "chosen_reference_index": best_index,
        "chosen_reference_type": best["type"],
        "reference_scores": scored,
    }


def evaluate_predictions(
    gold: dict[str, list[dict[str, str]]], predictions: dict[str, str]
) -> dict[str, Any]:
    scores = []
    by_type: dict[str, list[float]] = {
        "extractive": [],
        "abstractive": [],
        "boolean": [],
        "none": [],
    }
    missing = 0
    for question_id, references in gold.items():
        if question_id not in predictions:
            missing += 1
            scores.append(0.0)
            continue
        score = score_prediction(predictions[question_id], references)
        scores.append(score["answer_f1"])
        by_type[score["chosen_reference_type"]].append(score["answer_f1"])

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "Answer F1": mean(scores),
        "Answer F1 by type": {
            answer_type: mean(values) for answer_type, values in by_type.items()
        },
        "Missing predictions": missing,
    }


def build_query(question: str) -> str:
    return (
        "Answer the question using only the cached research paper. "
        "If the paper does not answer it, respond with Unanswerable. "
        "Give only a concise final answer, without explanation.\n\n"
        f"Question: {question}\nAnswer:"
    )


def _selection_hash(label: str, identifier: str) -> str:
    return sha256_bytes(
        "\x00".join((SELECTION_NAMESPACE, label, identifier)).encode()
    )


def _prefix_wire(context: str) -> str:
    return f"<|im_start|>user\n{context}"


def _closed_suffix_wire(query: str) -> str:
    return (
        f"\n\n{query}<|im_end|>\n<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    )


def _token_record(tokenize: Callable[[str], list[int]], text: str) -> dict[str, Any]:
    token_ids = list(tokenize(text))
    return {
        "token_ids": token_ids,
        "tokens": len(token_ids),
        "token_sha256": token_ids_sha256(token_ids),
    }


def selection_semantic_sha256(document: dict[str, Any]) -> str:
    immutable = {
        key: document[key]
        for key in (
            "schema",
            "provenance",
            "constraints",
            "split_integrity",
            "missingness",
            "eligibility",
            "papers",
        )
    }
    return sha256_bytes(canonical_json(immutable).encode())


def freeze_selection(
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    tokenize: Callable[[str], list[int]],
    *,
    train_metadata: dict[str, Any],
    validation_metadata: dict[str, Any],
    scorer_metadata: dict[str, Any],
    tokenizer_metadata: dict[str, Any],
    papers: int = DEFAULT_PAPERS,
    questions_per_paper: int = DEFAULT_QUESTIONS_PER_PAPER,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    response_budget: int = DEFAULT_RESPONSE_BUDGET,
    runtime_token_cap: int = DEFAULT_RUNTIME_TOKEN_CAP,
) -> dict[str, Any]:
    if papers <= 0 or questions_per_paper <= 0:
        raise ValueError("paper and question counts must be positive")
    train_paper_ids = {str(row["id"]) for row in train_rows}
    validation_paper_ids = {str(row["id"]) for row in validation_rows}
    if train_paper_ids & validation_paper_ids:
        raise AssertionError("QASPER train and validation paper IDs overlap")
    train_question_ids = {
        question["question_id"]
        for row in train_rows
        for question in paper_questions(row)
    }
    validation_question_ids = {
        question["question_id"]
        for row in validation_rows
        for question in paper_questions(row)
    }
    if train_question_ids & validation_question_ids:
        raise AssertionError("QASPER train and validation question IDs overlap")

    eligibility = []
    eligible = []
    paper_by_id = {str(row["id"]): row for row in validation_rows}
    for paper in validation_rows:
        paper_id = str(paper["id"])
        context, content_audit = render_complete_paper(paper)
        prefix = _token_record(tokenize, _prefix_wire(context))
        valid_questions = []
        invalid_questions = []
        for question in paper_questions(paper):
            try:
                references = official_answer_references(question["answers"])
            except (TypeError, ValueError) as error:
                invalid_questions.append(
                    {
                        "question_id": question["question_id"],
                        "reason": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            if not question["question"] or not question["question_id"]:
                invalid_questions.append(
                    {
                        "question_id": question["question_id"],
                        "reason": "empty question or question_id",
                    }
                )
                continue
            valid_questions.append({**question, "references": references})
        ranked_questions = sorted(
            valid_questions,
            key=lambda item: _selection_hash("question", item["question_id"]),
        )
        chosen_questions = ranked_questions[:questions_per_paper]
        layouts = []
        for item in chosen_questions:
            query = build_query(item["question"])
            query_record = _token_record(tokenize, query)
            suffix_record = _token_record(tokenize, _closed_suffix_wire(query))
            layouts.append(
                {
                    "question_id": item["question_id"],
                    "question": item["question"],
                    "question_selection_hash": _selection_hash(
                        "question", item["question_id"]
                    ),
                    "query": query,
                    "query_token_ids": query_record["token_ids"],
                    "query_tokens": query_record["tokens"],
                    "query_token_sha256": query_record["token_sha256"],
                    "suffix_token_ids": suffix_record["token_ids"],
                    "suffix_tokens": suffix_record["tokens"],
                    "suffix_token_sha256": suffix_record["token_sha256"],
                    "runtime_tokens": (
                        prefix["tokens"]
                        + suffix_record["tokens"]
                        + response_budget
                    ),
                    "references": item["references"],
                }
            )
        reasons = []
        if len(valid_questions) < questions_per_paper:
            reasons.append("fewer_than_required_scoreable_questions")
        if prefix["tokens"] > max_context_tokens:
            reasons.append("context_exceeds_selection_limit")
        if any(
            prefix["tokens"] + item["suffix_tokens"] > runtime_token_cap
            for item in layouts
        ):
            reasons.append("suffix_beyond_available_runtime_cap")
        if any(item["runtime_tokens"] > runtime_token_cap for item in layouts):
            reasons.append("response_budget_headroom_failure")
        record = {
            "paper_id": paper_id,
            "paper_selection_hash": _selection_hash("paper", paper_id),
            "context_sha256": sha256_bytes(context.encode()),
            "context_chars": len(context),
            "context_bytes": len(context.encode()),
            "prefix_tokens": prefix["tokens"],
            "prefix_token_sha256": prefix["token_sha256"],
            "content_audit": content_audit,
            "question_count": len(paper_questions(paper)),
            "scoreable_question_count": len(valid_questions),
            "invalid_questions": invalid_questions,
            "candidate_question_ids": [item["question_id"] for item in layouts],
            "candidate_question_selection_hashes": [
                item["question_selection_hash"] for item in layouts
            ],
            "candidate_suffix_tokens": [item["suffix_tokens"] for item in layouts],
            "candidate_runtime_tokens": [item["runtime_tokens"] for item in layouts],
            "eligible": not reasons,
            "exclusion_reasons": reasons,
        }
        eligibility.append(record)
        if not reasons:
            eligible.append(record)

    ranked_eligible = sorted(
        eligible, key=lambda item: item["paper_selection_hash"]
    )
    for rank, record in enumerate(ranked_eligible, start=1):
        record["eligible_rank"] = rank
    selected_records = ranked_eligible[:papers]
    if len(selected_records) != papers:
        raise AssertionError(
            f"only {len(selected_records)} validation papers meet frozen eligibility"
        )
    selected_ids = {item["paper_id"] for item in selected_records}
    for item in eligibility:
        item["selected"] = item["paper_id"] in selected_ids

    selected_papers = []
    for rank, record in enumerate(selected_records, start=1):
        paper = paper_by_id[record["paper_id"]]
        context, content_audit = render_complete_paper(paper)
        prefix = _token_record(tokenize, _prefix_wire(context))
        questions = []
        by_id = {item["question_id"]: item for item in paper_questions(paper)}
        for question_id in record["candidate_question_ids"]:
            item = by_id[question_id]
            references = official_answer_references(item["answers"])
            query = build_query(item["question"])
            query_record = _token_record(tokenize, query)
            suffix_record = _token_record(tokenize, _closed_suffix_wire(query))
            questions.append(
                {
                    "question_id": question_id,
                    "question": item["question"],
                    "question_selection_hash": _selection_hash(
                        "question", question_id
                    ),
                    "query": query,
                    "query_token_ids": query_record["token_ids"],
                    "query_tokens": query_record["tokens"],
                    "query_token_sha256": query_record["token_sha256"],
                    "suffix_token_ids": suffix_record["token_ids"],
                    "suffix_tokens": suffix_record["tokens"],
                    "suffix_token_sha256": suffix_record["token_sha256"],
                    "runtime_tokens": (
                        prefix["tokens"]
                        + suffix_record["tokens"]
                        + response_budget
                    ),
                    "references": references,
                    "references_sha256": sha256_bytes(
                        canonical_json(references).encode()
                    ),
                }
            )
        selected_papers.append(
            {
                "paper_id": record["paper_id"],
                "title": str(paper.get("title") or ""),
                "selection_rank": rank,
                "paper_selection_hash": record["paper_selection_hash"],
                "context": context,
                "context_source_fields": [
                    "title",
                    "abstract",
                    "full_text.section_name",
                    "full_text.paragraphs",
                    "figures_and_tables.file",
                    "figures_and_tables.caption",
                ],
                "content_audit": content_audit,
                "context_sha256": sha256_bytes(context.encode()),
                "context_chars": len(context),
                "context_bytes": len(context.encode()),
                "prefix_token_ids": prefix["token_ids"],
                "prefix_tokens": prefix["tokens"],
                "prefix_token_sha256": prefix["token_sha256"],
                "questions": questions,
            }
        )

    missingness = {
        "validation_papers_with_missing_fields": sum(
            bool(item["content_audit"]["missing_fields"]) for item in eligibility
        ),
        "selected_papers_with_missing_fields": sum(
            bool(paper["content_audit"]["missing_fields"])
            for paper in selected_papers
        ),
        "selected_papers_without_figure_table_records": sum(
            paper["content_audit"]["figure_table_record_count"] == 0
            for paper in selected_papers
        ),
        "selected_missing_field_counts": dict(
            Counter(
                missing
                for paper in selected_papers
                for missing in paper["content_audit"]["missing_fields"]
            )
        ),
    }
    document = {
        "status": "frozen",
        "schema": "onetriangle.qasper-selection.v2",
        "provenance": {
            "dataset_id": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "official_scorer_url": OFFICIAL_SCORER_URL,
            "official_scorer_revision": OFFICIAL_SCORER_REVISION,
            "source_model_id": SOURCE_MODEL_ID,
            "source_model_revision": SOURCE_MODEL_REVISION,
            "target_model_id": TARGET_MODEL_ID,
            "target_model_revision": TARGET_MODEL_REVISION,
            "mapper_sha256": MAPPER_SHA256,
            "tokenizer": tokenizer_metadata,
            "train": train_metadata,
            "validation": validation_metadata,
            "official_scorer_file": scorer_metadata,
            "test_split_accessed": False,
            "context_renderer": "complete-paper-v2",
            "context_source_fields": [
                "title",
                "abstract",
                "full_text.section_name",
                "full_text.paragraphs",
                "figures_and_tables.file",
                "figures_and_tables.caption",
            ],
            "paper_ranking": (
                "sha256(namespace NUL 'paper' NUL paper_id), after scoreable-question and token admission"
            ),
            "question_ranking": (
                "sha256(namespace NUL 'question' NUL question_id), after official reference validation"
            ),
            "outcome_filter": False,
            "answer_f1": "maximum official normalized token F1 over human references",
        },
        "constraints": {
            "papers": papers,
            "questions_per_paper": questions_per_paper,
            "max_context_tokens": max_context_tokens,
            "response_budget": response_budget,
            "runtime_token_cap": runtime_token_cap,
            "never_truncate_context": True,
        },
        "split_integrity": {
            "train_papers": len(train_paper_ids),
            "validation_papers": len(validation_paper_ids),
            "paper_id_overlap": 0,
            "train_questions": len(train_question_ids),
            "validation_questions": len(validation_question_ids),
            "question_id_overlap": 0,
        },
        "missingness": missingness,
        "eligibility": eligibility,
        "papers": selected_papers,
    }
    document["selection_semantic_sha256"] = selection_semantic_sha256(document)
    return document


def _validate_token_record(
    item: dict[str, Any], prefix: str, expected_ids: list[int] | None = None
) -> None:
    ids = item[f"{prefix}_token_ids"]
    if item[f"{prefix}_tokens"] != len(ids):
        raise AssertionError(f"stored {prefix} token count changed")
    if item[f"{prefix}_token_sha256"] != token_ids_sha256(ids):
        raise AssertionError(f"stored {prefix} token hash changed")
    if expected_ids is not None and ids != expected_ids:
        raise AssertionError(f"stored {prefix} token IDs changed")


def validate_frozen_selection(
    document: dict[str, Any],
    tokenize: Callable[[str], list[int]] | None = None,
    *,
    expected_semantic_sha256: str | None = None,
) -> None:
    if (
        document.get("status") != "frozen"
        or document.get("schema") != "onetriangle.qasper-selection.v2"
    ):
        raise AssertionError("QASPER selection is not a frozen v2 artifact")
    if document.get("provenance", {}).get("test_split_accessed") is not False:
        raise AssertionError("QASPER test split access is forbidden")
    constraints = document["constraints"]
    papers = document["papers"]
    eligibility = document["eligibility"]
    if len(papers) != constraints["papers"]:
        raise AssertionError("frozen QASPER paper coverage is incomplete")
    if len(eligibility) != document["split_integrity"]["validation_papers"]:
        raise AssertionError("frozen QASPER eligibility population is incomplete")

    ranked_eligible = sorted(
        (item for item in eligibility if item["eligible"]),
        key=lambda item: item["paper_selection_hash"],
    )
    selected_ids = [item["paper_id"] for item in ranked_eligible[: len(papers)]]
    if selected_ids != [paper["paper_id"] for paper in papers]:
        raise AssertionError("frozen QASPER paper ranking changed")
    if len({item["paper_id"] for item in eligibility}) != len(eligibility):
        raise AssertionError("frozen QASPER eligibility has duplicate paper IDs")

    question_ids = []
    for paper in papers:
        context = paper["context"]
        if sha256_bytes(context.encode()) != paper["context_sha256"]:
            raise AssertionError("frozen QASPER context hash changed")
        expected_prefix = tokenize(_prefix_wire(context)) if tokenize else None
        _validate_token_record(paper, "prefix", expected_prefix)
        if paper["prefix_tokens"] > constraints["max_context_tokens"]:
            raise AssertionError("frozen QASPER context exceeds selection limit")
        questions = paper["questions"]
        if len(questions) != constraints["questions_per_paper"]:
            raise AssertionError("frozen QASPER question coverage is incomplete")
        expected_question_order = sorted(
            questions,
            key=lambda item: _selection_hash("question", item["question_id"]),
        )
        if questions != expected_question_order:
            raise AssertionError("frozen QASPER question ranking changed")
        for question in questions:
            question_ids.append(question["question_id"])
            if question["query"] != build_query(question["question"]):
                raise AssertionError("frozen QASPER query layout changed")
            if question["question_selection_hash"] != _selection_hash(
                "question", question["question_id"]
            ):
                raise AssertionError("frozen QASPER question hash changed")
            if question["references_sha256"] != sha256_bytes(
                canonical_json(question["references"]).encode()
            ):
                raise AssertionError("frozen QASPER answer references changed")
            if not question["references"]:
                raise AssertionError("frozen QASPER question has no references")
            expected_query = tokenize(question["query"]) if tokenize else None
            expected_suffix = (
                tokenize(_closed_suffix_wire(question["query"])) if tokenize else None
            )
            _validate_token_record(question, "query", expected_query)
            _validate_token_record(question, "suffix", expected_suffix)
            runtime_tokens = (
                paper["prefix_tokens"]
                + question["suffix_tokens"]
                + constraints["response_budget"]
            )
            if question["runtime_tokens"] != runtime_tokens:
                raise AssertionError("frozen QASPER runtime token total changed")
            if runtime_tokens > constraints["runtime_token_cap"]:
                raise AssertionError("frozen QASPER case exceeds runtime token cap")
    if len(question_ids) != len(set(question_ids)):
        raise AssertionError("frozen QASPER question IDs are not unique")

    observed = selection_semantic_sha256(document)
    if document.get("selection_semantic_sha256") != observed:
        raise AssertionError("frozen QASPER semantic digest changed")
    if expected_semantic_sha256 is not None and observed != expected_semantic_sha256:
        raise AssertionError("QASPER selection differs from pinned expected receipt")


def validate_selection_receipt(
    selection_path: Path, receipt_path: Path
) -> dict[str, Any]:
    if EXPECTED_SELECTION_SEMANTIC_SHA256.startswith("PENDING"):
        raise AssertionError("QASPER expected selection constants are not frozen")
    receipt_bytes = receipt_path.read_bytes()
    if sha256_bytes(receipt_bytes) != EXPECTED_RECEIPT_FILE_SHA256:
        raise AssertionError("QASPER expected receipt file hash changed")
    receipt = json.loads(receipt_bytes)
    selection_bytes = selection_path.read_bytes()
    if sha256_bytes(selection_bytes) != EXPECTED_SELECTION_FILE_SHA256:
        raise AssertionError("QASPER frozen selection file hash changed")
    if receipt.get("selection_file_sha256") != EXPECTED_SELECTION_FILE_SHA256:
        raise AssertionError("QASPER receipt selection file hash differs")
    if (
        receipt.get("selection_semantic_sha256")
        != EXPECTED_SELECTION_SEMANTIC_SHA256
    ):
        raise AssertionError("QASPER receipt semantic digest differs")
    return receipt
