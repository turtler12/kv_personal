#!/usr/bin/env python3
"""Generate v4 operational QA with revision/service correlations removed.

V4 preserves the four-task v3 schema while drawing every rollback revision from
independent per-document entropy. Half of the training records are paired
counterfactual variants: the same operational record receives another random
revision, making the revision unrecoverable from its service identifier.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any

import dataset_v3


DEFAULT_SEED = 20261005
DEFAULT_COUNTS = {"train": 512, "dev": 64, "test": 128}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode()).hexdigest()


def _random_revision(rng: random.Random, excluded: set[str]) -> str:
    while True:
        revision = f"rev-{rng.randrange(10_000):04d}.{rng.randrange(1_000):03d}"
        if revision not in excluded:
            excluded.add(revision)
            return revision


def _replace_revisions(
    facts: list[dict[str, Any]], revision_seed: int
) -> list[dict[str, Any]]:
    rng = random.Random(revision_seed)
    excluded: set[str] = set()
    replaced = []
    for original in facts:
        item = dict(original)
        item["rollback_revision"] = _random_revision(rng, excluded)
        replaced.append(item)
    return replaced


def _rendered_revisions(context: str) -> list[str]:
    return re.findall(r"Rollback configuration is pinned to (rev-\d{4}\.\d{3})\.", context)


def _document(
    split: str,
    index: int,
    *,
    fact_seed: int,
    revision_seed: int,
    paired_variant: bool,
) -> dict[str, Any]:
    fact_rng = random.Random(fact_seed)
    primary = dataset_v3._facts(split, index, fact_rng)
    distractors = [
        dataset_v3._facts(
            split, index + 20_000 + offset, fact_rng, distractor=offset + 1
        )
        for offset in range(2 + fact_rng.randrange(4))
    ]
    primary, *distractors = _replace_revisions(
        [primary, *distractors], revision_seed
    )
    target_tokens = dataset_v3.TARGET_LENGTHS[
        (index + fact_rng.randrange(len(dataset_v3.TARGET_LENGTHS)))
        % len(dataset_v3.TARGET_LENGTHS)
    ]
    context = dataset_v3._render_context(
        primary, distractors, fact_rng, target_tokens
    )
    rendered = _rendered_revisions(context)
    all_revisions = [
        item["rollback_revision"] for item in [primary, *distractors]
    ]
    if sorted(rendered) != sorted(all_revisions) or len(rendered) != len(set(rendered)):
        raise AssertionError("rendered rollback revisions are missing or duplicated")
    if context.count(primary["rollback_revision"]) != 1:
        raise AssertionError("primary rollback revision must occur exactly once")

    control_rng = random.Random(revision_seed ^ 0xA4F02D813B7C9651)
    wrong_revision = _random_revision(control_rng, set(all_revisions))
    if wrong_revision in context:
        raise AssertionError("counterfactual revision already occurs in source context")
    wrong_context = context.replace(primary["rollback_revision"], wrong_revision, 1)
    if wrong_context != context.replace(primary["rollback_revision"], wrong_revision):
        raise AssertionError("primary revision replacement was not unique")

    questions = [
        {
            "query": f"For {primary['service']}, copy only the configured rollback revision.",
            "answer": primary["rollback_revision"],
            "category": "exact_identifier_copy",
        },
        {
            "query": f"Who is the accountable owner of {primary['service']}? Return only the name.",
            "answer": primary["owner"],
            "category": "service_owner_lookup",
        },
        {
            "query": f"Follow incident route {primary['route_id']} and return only its runbook ID.",
            "answer": primary["runbook_id"],
            "category": "two_hop_route_to_runbook",
        },
        {
            "query": f"For {primary['service']}, add primary and standby capacity. Return only the total.",
            "answer": str(
                primary["primary_capacity"] + primary["standby_capacity"]
            ),
            "category": "grounded_capacity_arithmetic",
        },
    ]
    for question in questions:
        question["query"] += (
            " Your entire response must be exactly the requested value. Do not include a sentence, label, Markdown, or explanation."
        )
    signature = _sha256({"primary": primary, "distractors": distractors})
    document = {
        "id": f"{split}-v4-document-{index + 1:05d}-{signature[:10]}",
        "context": context,
        "questions": questions,
        "fact_signature": signature,
        "control": {
            "wrong_context": wrong_context,
            "wrong_context_question0_answer": wrong_revision,
            "guarantee": "wrong_context changes exactly one occurrence: the primary service rollback revision",
        },
    }
    if split == "train":
        document["training_intervention"] = {
            "counterfactual_pair_index": index // 2,
            "variant": "random_revision_counterfactual"
            if paired_variant
            else "random_revision_base",
        }
    _assert_document_grounding(document)
    return document


def _assert_document_grounding(document: dict[str, Any]) -> None:
    context = document["context"]
    question = document["questions"][0]
    answer = question["answer"]
    control = document["control"]
    wrong = control["wrong_context_question0_answer"]
    if context.count(answer) != 1 or wrong in context:
        raise ValueError("Q0 answer must occur exactly once only in its native context")
    if control["wrong_context"].count(wrong) != 1 or answer in control["wrong_context"]:
        raise ValueError("counterfactual context must contain only its replacement answer")
    if control["wrong_context"] != context.replace(answer, wrong, 1):
        raise ValueError("counterfactual context changed more than the primary revision")
    for unchanged in document["questions"][1:3]:
        if unchanged["answer"] not in context or unchanged["answer"] not in control["wrong_context"]:
            raise ValueError("counterfactual context changed another grounded answer")


def assert_split_integrity(splits: dict[str, list[dict[str, Any]]]) -> None:
    dataset_v3.assert_split_integrity(splits)
    for split, documents in splits.items():
        for document in documents:
            _assert_document_grounding(document)
            rendered = _rendered_revisions(document["context"])
            if len(rendered) != len(set(rendered)):
                raise ValueError("rollback revisions must be unique within each document")
            if split != "train" and "training_intervention" in document:
                raise ValueError("dev/test must not carry paired-training metadata")


def build_dataset(
    *,
    seed: int = DEFAULT_SEED,
    train_documents: int = DEFAULT_COUNTS["train"],
    dev_documents: int = DEFAULT_COUNTS["dev"],
    test_documents: int = DEFAULT_COUNTS["test"],
) -> dict[str, Any]:
    counts = {
        "train": train_documents,
        "dev": dev_documents,
        "test": test_documents,
    }
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in counts.values()
    ):
        raise ValueError("split document counts must be positive integers")
    if train_documents % 2:
        raise ValueError("train_documents must be even for paired counterfactual training")
    split_seeds = {
        split: int.from_bytes(
            hashlib.sha256(f"v4:{seed}:{split}".encode()).digest()[:8], "big"
        )
        for split in counts
    }
    splits: dict[str, list[dict[str, Any]]] = {}
    for split, count in counts.items():
        documents = []
        for position in range(count):
            if split == "train":
                base_position = position // 2
                source_index = base_position
                fact_seed = split_seeds[split] + base_position * 104_729
                paired_variant = position % 2 == 1
            else:
                source_index = position
                fact_seed = split_seeds[split] + position * 104_729
                paired_variant = False
            revision_seed = int.from_bytes(
                hashlib.sha256(
                    f"v4-revision:{seed}:{split}:{position}".encode()
                ).digest()[:8],
                "big",
            )
            documents.append(
                _document(
                    split,
                    source_index,
                    fact_seed=fact_seed,
                    revision_seed=revision_seed,
                    paired_variant=paired_variant,
                )
            )
        splits[split] = documents
    assert_split_integrity(splits)
    return {
        "metadata": {
            "schema": "onetriangle.synthetic-operational-qa.v4",
            "seed": seed,
            "purpose": "counterfactual-robust small-to-large cache-transfer training and fresh heldout evaluation",
            "v4_intervention": "Every rollback revision is sampled independently of service identifiers; half of training documents are alternate random-revision variants of a paired operational record.",
            "motivation": "A frozen v3 evaluation exposed weaker revision counterfactual behavior despite strong main-task accuracy.",
            "case_choice_policy": "The intervention targets the failure class only; no v3 test example or outcome was read to construct v4 records.",
            "scope": "The v3 four-question operational schema with a targeted rollback-revision decorrelation intervention.",
            "split_document_counts": counts,
            "questions_per_document": 4,
            "training_counterfactual_variant_documents": train_documents // 2,
            "revision_generation_contract": "Independent deterministic PRNG draws keyed by v4 seed, split, and document position; no split/index/service numeric prefix is used in revision values.",
            "counterfactual_contract": "wrong_context changes exactly one primary rollback occurrence to another independent value absent from the source context.",
            "split_isolation_contract": "Fresh v4 seed and unique complete fact signatures; dev/test are not paired training records.",
            "approximate_context_token_targets": list(dataset_v3.TARGET_LENGTHS),
            "context_token_measure": "dependency-free whitespace estimate; capture records actual Qwen tokens",
            "source_evidence": {
                "kind": "fully synthetic",
                "external_or_natural_corpus_used": False,
                "description": "V3 local templates with a versioned v4 random-revision intervention.",
            },
            "fact_signature_algorithm": "sha256 over canonical primary and distractor fact objects after v4 revision replacement",
            "dev_split_sha256": _sha256(splits["dev"]),
            "test_split_sha256": _sha256(splits["test"]),
            "test_split_sealed_before_training": True,
            "test_outcomes_included": False,
            "training_visibility": "Training loaders return train/dev only; test must not drive selection.",
        },
        "splits": splits,
    }


def load_training_splits(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    data = json.loads(Path(path).read_text())
    splits = data.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("dataset must contain a splits object")
    assert_split_integrity(splits)
    return {"train": splits["train"], "dev": splits["dev"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-documents", type=int, default=DEFAULT_COUNTS["train"])
    parser.add_argument("--dev-documents", type=int, default=DEFAULT_COUNTS["dev"])
    parser.add_argument("--test-documents", type=int, default=DEFAULT_COUNTS["test"])
    args = parser.parse_args()
    dataset = build_dataset(
        seed=args.seed,
        train_documents=args.train_documents,
        dev_documents=args.dev_documents,
        test_documents=args.test_documents,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dataset, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps({"output": str(args.output), **dataset["metadata"]}, sort_keys=True)
    )


if __name__ == "__main__":
    main()
