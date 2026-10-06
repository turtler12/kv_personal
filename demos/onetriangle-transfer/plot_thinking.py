#!/usr/bin/env python3
"""Plot closed-output versus explicit-thinking compositional results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ARMS = ("source_native", "target_native", "mapped")
ARM_LABELS = {
    "source_native": "8B native",
    "target_native": "32B native",
    "mapped": "8B → 32B",
}
COLORS = {"source_native": "#9298a1", "target_native": "#141b22", "mapped": "#317f6b"}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _validated_questions(document: dict[str, Any]) -> list[dict[str, Any]]:
    questions = []
    for question_index, question in enumerate(document.get("questions", [])):
        expected_id = f"{document['id']}:q{question_index}:{question['category']}"
        if question.get("question_id") != expected_id:
            raise ValueError(f"invalid question ID: {question.get('question_id')}")
        questions.append(
            {key: value for key, value in question.items() if key != "question_id"}
        )
    if len(questions) != 2:
        raise ValueError(f"{document['id']} must contain exactly two questions")
    signature = hashlib.sha256(
        _canonical_json({"context": document["context"], "questions": questions}).encode()
    ).hexdigest()
    if not document["id"].endswith(signature[:10]):
        raise ValueError(f"{document['id']} does not bind its recorded context/questions")
    return questions


def _index_rows(
    rows: list[dict[str, Any]],
    *,
    document_questions: dict[str, list[dict[str, Any]]],
    thinking: bool,
) -> dict[tuple[str, int, str], dict[str, Any]]:
    indexed = {}
    for row in rows:
        document_id = row.get("document_id")
        if document_id not in document_questions:
            if thinking:
                raise ValueError(f"thinking row references unselected document {document_id}")
            continue
        questions = document_questions[document_id]
        if thinking:
            matches = [
                index
                for index, question in enumerate(questions)
                if row.get("question_id")
                == f"{document_id}:q{index}:{question['category']}"
            ]
            if len(matches) != 1:
                raise ValueError(f"invalid thinking question ID: {row.get('question_id')}")
            question_index = matches[0]
        else:
            question_index = int(row.get("question_index", -1))
        arm = row.get("arm")
        key = (document_id, question_index, arm)
        if question_index not in range(2) or arm not in ARMS:
            raise ValueError(f"invalid comparison row key: {key}")
        if key in indexed:
            raise ValueError(f"duplicate comparison row: {key}")
        question = questions[question_index]
        for field in ("category", "services", "query", "answer"):
            if row.get(field) != question[field]:
                raise ValueError(f"{key} differs from generated question field {field}")
        indexed[key] = row
    return indexed


def load_comparison(
    thinking_path: Path, closed_path: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    thinking = json.loads(thinking_path.read_text())
    closed = json.loads(closed_path.read_text())
    if thinking.get("status") != "complete" or closed.get("status") != "complete":
        raise ValueError("both thinking and closed probes must be complete")
    thinking_provenance = thinking.get("provenance") or {}
    closed_provenance = closed.get("provenance") or {}
    mapper_sha256 = thinking_provenance.get("mapper_sha256")
    if not mapper_sha256 or closed_provenance.get("mapper_sha256") != mapper_sha256:
        raise ValueError("thinking and closed probes must use the same mapper SHA-256")
    if thinking_provenance.get("max_new_tokens") != 1024:
        raise ValueError("thinking probe must use the fixed 1024-token budget")
    if closed_provenance.get("max_new_tokens") != 48:
        raise ValueError("closed probe must use the fixed 48-token budget")
    dataset = thinking.get("dataset") or {}
    documents = dataset.get("selected_documents")
    if (
        not isinstance(documents, list)
        or len(documents) != 4
        or dataset.get("generated_documents") != 32
    ):
        raise ValueError("thinking probe must select four documents from generated 32")
    expected_ids = [f"compositional-{index:03d}-" for index in range(1, 5)]
    if any(
        not document.get("id", "").startswith(expected)
        for document, expected in zip(documents, expected_ids, strict=True)
    ):
        raise ValueError("thinking probe did not select the canonical first four documents")
    document_questions = {
        document["id"]: _validated_questions(document) for document in documents
    }
    thinking_rows = thinking.get("rows")
    closed_rows = closed.get("rows")
    if not isinstance(thinking_rows, list) or not isinstance(closed_rows, list):
        raise ValueError("probe rows must be lists")
    thinking_index = _index_rows(
        thinking_rows, document_questions=document_questions, thinking=True
    )
    closed_index = _index_rows(
        closed_rows, document_questions=document_questions, thinking=False
    )
    expected_keys = {
        (document_id, question_index, arm)
        for document_id in document_questions
        for question_index in range(2)
        for arm in ARMS
    }
    if len(thinking_rows) != 24 or set(thinking_index) != expected_keys:
        raise ValueError("thinking probe must contain exactly the complete 24-row design")
    if set(closed_index) != expected_keys:
        raise ValueError("closed probe is missing matched first-four-document rows")
    for key in sorted(expected_keys):
        thinking_row = thinking_index[key]
        closed_row = closed_index[key]
        if thinking_row.get("context_tokens") != closed_row.get("context_tokens"):
            raise ValueError(f"{key} context token counts differ")
        score = thinking_row.get("score") or {}
        required_scores = {
            "raw_exact_eos",
            "parsed_final_exact_eos",
            "valid_delimiter",
            "eos",
            "truncated",
        }
        if not required_scores.issubset(score):
            raise ValueError(f"{key} is missing thinking score evidence")
        if not isinstance((thinking_row.get("decode") or {}).get("generation_token_ids"), list):
            raise ValueError(f"{key} is missing raw thinking token IDs")
        if not isinstance((closed_row.get("decode") or {}).get("generation_token_ids"), list):
            raise ValueError(f"{key} is missing raw closed token IDs")

    metrics = {"arms": []}
    for arm in ARMS:
        arm_keys = sorted(key for key in expected_keys if key[2] == arm)
        thinking_items = [thinking_index[key] for key in arm_keys]
        closed_items = [closed_index[key] for key in arm_keys]
        metrics["arms"].append(
            {
                "arm": arm,
                "total": 8,
                "closed_passed": sum(bool(row["correct"]) for row in closed_items),
                "thinking_parsed_passed": sum(
                    bool(row["score"]["parsed_final_exact_eos"])
                    for row in thinking_items
                ),
                "thinking_raw_passed": sum(
                    bool(row["score"]["raw_exact_eos"]) for row in thinking_items
                ),
                "closed_median_generated_tokens": statistics.median(
                    row["decode"]["generated_tokens"] for row in closed_items
                ),
                "thinking_median_generated_tokens": statistics.median(
                    row["decode"]["generated_tokens"] for row in thinking_items
                ),
                "thinking_truncations": sum(
                    bool(row["score"]["truncated"]) for row in thinking_items
                ),
            }
        )
    return thinking, closed, metrics


def plot(thinking_path: Path, closed_path: Path, output: Path) -> dict[str, Any]:
    thinking, _closed, metrics = load_comparison(thinking_path, closed_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    arms = metrics["arms"]
    x = list(range(len(arms)))
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))

    closed_values = [100 * item["closed_passed"] / item["total"] for item in arms]
    thinking_values = [
        100 * item["thinking_parsed_passed"] / item["total"] for item in arms
    ]
    axes[0].bar(
        [value - width / 2 for value in x],
        closed_values,
        width,
        color="#9298a1",
        label="Closed output · final exact + EOS",
    )
    axes[0].bar(
        [value + width / 2 for value in x],
        thinking_values,
        width,
        color="#317f6b",
        label="Thinking · parsed final exact + EOS",
    )
    for index, item in enumerate(arms):
        axes[0].text(
            index - width / 2,
            min(closed_values[index] + 3, 106),
            f"{item['closed_passed']}/8",
            ha="center",
            fontsize=9,
        )
        axes[0].text(
            index + width / 2,
            min(thinking_values[index] + 3, 106),
            f"parsed {item['thinking_parsed_passed']}/8\nraw {item['thinking_raw_passed']}/8",
            ha="center",
            fontsize=8,
        )
    axes[0].set(
        xticks=x,
        xticklabels=[ARM_LABELS[item["arm"]] for item in arms],
        ylim=(0, 112),
        ylabel="Matched questions (%)",
        title="Final-answer quality on the same eight questions",
    )
    axes[0].grid(axis="y", alpha=0.18)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")

    closed_tokens = [item["closed_median_generated_tokens"] for item in arms]
    thinking_tokens = [item["thinking_median_generated_tokens"] for item in arms]
    axes[1].bar(
        [value - width / 2 for value in x],
        closed_tokens,
        width,
        color="#9298a1",
        label="Closed output · 48-token cap",
    )
    axes[1].bar(
        [value + width / 2 for value in x],
        thinking_tokens,
        width,
        color="#317f6b",
        label="Thinking · 1,024-token cap",
    )
    for index, item in enumerate(arms):
        axes[1].text(
            index - width / 2,
            closed_tokens[index] + 12,
            f"{closed_tokens[index]:g}",
            ha="center",
            fontsize=9,
        )
        axes[1].text(
            index + width / 2,
            thinking_tokens[index] + 12,
            f"{thinking_tokens[index]:g}\n({item['thinking_truncations']} truncated)",
            ha="center",
            fontsize=8,
        )
    axes[1].axhline(1024, color="#8B929C", linestyle="--", linewidth=1)
    axes[1].set(
        xticks=x,
        xticklabels=[ARM_LABELS[item["arm"]] for item in arms],
        ylim=(0, 1125),
        ylabel="Median generated output tokens",
        title="Output length includes the reasoning block",
    )
    axes[1].grid(axis="y", alpha=0.18)
    axes[1].legend(
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
        fontsize=8,
        loc="upper left",
    )

    mapper = thinking["provenance"]["mapper_sha256"][:12]
    fig.suptitle(f"Frozen V4 mapper · explicit thinking tradeoff · {mapper}", fontweight="bold")
    fig.text(
        0.05,
        0.01,
        "Exploratory matched probe: first 4 of the canonical 32 generated documents × 2 questions. "
        "Closed output uses a 48-token cap; thinking intentionally uses 1,024. Prompt suffixes also differ by mode, "
        "so this is a measured quality/output-length tradeoff, not a controlled prompt-or-budget comparison. "
        "Thinking quality scores only content after exactly one </think> delimiter and requires EOS; raw whole-output exact is shown separately.",
        fontsize=8,
        color="#5F6670",
        wrap=True,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(output, dpi=190, facecolor="white")
    svg = output.with_suffix(".svg")
    fig.savefig(svg, facecolor="white")
    plt.close(fig)
    return {"png": str(output), "svg": str(svg), "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thinking", type=Path, required=True)
    parser.add_argument("--closed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(plot(args.thinking, args.closed, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
