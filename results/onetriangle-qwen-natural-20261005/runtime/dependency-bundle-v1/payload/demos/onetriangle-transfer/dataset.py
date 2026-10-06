#!/usr/bin/env python3
"""Create a reproducible document-QA corpus for cache-transfer experiments.

The contexts are plain operational documents.  The training runtime owns the
ChatML wrapping: it must feed each ``context`` through
``engine._canonical_context_ids`` and append questions through its decode suffix
path.  This generator deliberately does not put model-specific special tokens
or answer instructions in the context itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any


DEFAULT_SEED = 20261003
DEFAULT_COUNTS = {"train": 128, "dev": 32, "test": 64}
SPLIT_LEXICONS = {
    "train": ("amber", "cobalt", "ember", "marble", "saffron", "tangent"),
    "dev": ("harbor", "maple", "orchid", "quartz", "ripple", "thistle"),
    "test": ("willow", "yarrow", "zenith", "birch", "cinder", "dune"),
}
OWNERS = {
    "train": ("Ari Bell", "Mina Cho", "Drew Ives", "Nora Voss"),
    "dev": ("Pia North", "Omar Reed", "Lena Frost", "Toby Vale"),
    "test": ("Iris West", "Gabe Stone", "Rhea Park", "Seth Lane"),
}
NEUTRAL_FILLER = (
    "This appendix records routine operating context for later review. "
    "It does not change service ownership, identifiers, capacity, routes, or decisions. "
    "Readers should use the named fields in the service record for operational actions."
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def approximate_token_count(text: str) -> int:
    """Stable whitespace-token estimate for dependency-free length variants."""

    return len(re.findall(r"\S+", text))


def pad_context(
    context: str, target_tokens: int | None = None, *, context_repeat: int = 0
) -> str:
    """Append readable, non-factual material without changing task answers.

    ``target_tokens`` is a deterministic whitespace-token lower bound. Actual
    Qwen tokenizer lengths differ, so GPU capture should record its real token
    count and perform any final tokenizer-specific padding there.
    """

    if context_repeat < 0:
        raise ValueError("context_repeat must be non-negative")
    if target_tokens is not None and target_tokens <= 0:
        raise ValueError("target_tokens must be positive when provided")
    padded = context
    for _ in range(context_repeat):
        padded += "\n\n" + NEUTRAL_FILLER
    if target_tokens is None:
        return padded
    filler_words = NEUTRAL_FILLER.split()
    while approximate_token_count(padded) < target_tokens:
        missing = target_tokens - approximate_token_count(padded)
        words = filler_words[: max(1, min(missing, len(filler_words)))]
        padded += "\n\n" + " ".join(words)
    return padded


def _document(
    split: str,
    index: int,
    rng: random.Random,
    *,
    context_repeat: int,
    target_tokens: int | None,
) -> dict[str, Any]:
    lexicon = SPLIT_LEXICONS[split]
    stem = lexicon[index % len(lexicon)]
    serial = f"{index + 1:03d}"
    nonce = rng.randrange(10_000, 99_999)
    split_code = split[0].upper()
    service = f"{stem}-{split}-relay-{serial}"
    project = f"PRJ-{split_code}{serial}-{nonce % 97:02d}"
    change_id = f"CHG-{split_code}{nonce}-{serial}"
    route_id = f"ROUTE-{split_code}{serial}-{nonce % 1000:03d}"
    runbook_id = f"RB-{split_code}{nonce % 1000:03d}-{serial}"
    rollback_revision = f"rev-{split_code}{nonce % 500:03d}.{(index * 7 + 3) % 100:02d}"
    wrong_rollback_revision = (
        f"rev-{split_code}{(nonce + 211) % 500:03d}.{(index * 7 + 4) % 100:02d}"
    )
    owner = OWNERS[split][index % len(OWNERS[split])]
    decision = (
        "approve staged rollout" if index % 2 == 0 else "hold rollout for verification"
    )
    primary_capacity = 2 + (index % 7)
    standby_capacity = 3 + ((index * 3) % 8)
    total_capacity = primary_capacity + standby_capacity

    facts = {
        "service": service,
        "project": project,
        "change_id": change_id,
        "route_id": route_id,
        "runbook_id": runbook_id,
        "rollback_revision": rollback_revision,
        "owner": owner,
        "decision": decision,
        "primary_capacity": primary_capacity,
        "standby_capacity": standby_capacity,
    }
    context = f"""Service deployment record: {service}

The {project} review records the decision to {decision}. The accountable owner is {owner}. The approved change request is {change_id}.

Configuration: {service} uses rollback revision {rollback_revision}. It reserves {primary_capacity} primary capacity units and {standby_capacity} standby capacity units.

Routing reference: incidents for {service} follow {route_id}. The {route_id} routing record points to runbook {runbook_id}. The runbook is the reference to use after the route is resolved.

This record is a factual deployment note for the current review window."""
    context = pad_context(context, target_tokens, context_repeat=context_repeat)
    wrong_context = context.replace(rollback_revision, wrong_rollback_revision, 1)
    if wrong_context == context:
        raise AssertionError("counterfactual construction did not alter the context")

    questions = [
        {
            "query": f"For {service}, return only the configured rollback revision.",
            "answer": rollback_revision,
            "category": "service_config_lookup",
        },
        {
            "query": f"For {project}, return only the accountable owner.",
            "answer": owner,
            "category": "meeting_decision_ownership",
        },
        {
            "query": f"For {service}, return only the approved change request ID.",
            "answer": change_id,
            "category": "reference_id_lookup",
        },
    ]
    if index % 2 == 0:
        questions.append(
            {
                "query": f"Follow {route_id} and return only the resulting runbook ID.",
                "answer": runbook_id,
                "category": "two_hop_routing_reference",
            }
        )
    else:
        questions.append(
            {
                "query": f"For {service}, return only the total reserved capacity units.",
                "answer": str(total_capacity),
                "category": "grounded_arithmetic_aggregation",
            }
        )
    signature = _sha256({"split": split, **facts})
    return {
        "id": f"{split}-document-{serial}-{nonce}",
        "context": context,
        "questions": questions,
        "fact_signature": signature,
        "control": {
            "wrong_context": wrong_context,
            "wrong_context_question0_answer": wrong_rollback_revision,
            "guarantee": "wrong_context changes the answer to questions[0] while preserving document structure",
        },
    }


def assert_split_integrity(splits: dict[str, list[dict[str, Any]]]) -> None:
    """Fail closed on duplicate document/fact identities or invalid controls."""

    expected = {"train", "dev", "test"}
    if set(splits) != expected:
        raise ValueError("splits must contain exactly train, dev, and test")
    ids: set[str] = set()
    signatures: set[str] = set()
    identifiers_by_split: dict[str, set[str]] = {}
    for split, documents in splits.items():
        split_identifiers: set[str] = set()
        for document in documents:
            if len(document.get("questions", [])) != 4:
                raise ValueError(
                    f"{document.get('id')}: every document must have four questions"
                )
            if document["id"] in ids or document["fact_signature"] in signatures:
                raise ValueError("document or factual signature leakage across splits")
            ids.add(document["id"])
            signatures.add(document["fact_signature"])
            for question in document["questions"]:
                if not isinstance(question["query"], str) or not isinstance(
                    question["answer"], str
                ):
                    raise ValueError(
                        "questions must contain string query and answer values"
                    )
            control = document["control"]
            if control["wrong_context"] == document["context"]:
                raise ValueError("wrong_context must differ from context")
            if (
                control["wrong_context_question0_answer"]
                == document["questions"][0]["answer"]
            ):
                raise ValueError("wrong_context must change question zero's answer")
            split_identifiers.add(document["id"].split("-document-", 1)[0])
        identifiers_by_split[split] = split_identifiers
    if any(
        identifiers_by_split[left] & identifiers_by_split[right]
        for left in expected
        for right in expected
        if left != right
    ):
        raise ValueError("split vocabulary leakage")


def build_dataset(
    *,
    seed: int = DEFAULT_SEED,
    train_documents: int = DEFAULT_COUNTS["train"],
    dev_documents: int = DEFAULT_COUNTS["dev"],
    test_documents: int = DEFAULT_COUNTS["test"],
    context_repeat: int = 0,
    context_tokens: int | None = None,
) -> dict[str, Any]:
    """Build a reproducible corpus; no task outcomes are generated here."""

    counts = {"train": train_documents, "dev": dev_documents, "test": test_documents}
    if any(not isinstance(value, int) or value <= 0 for value in counts.values()):
        raise ValueError("split document counts must be positive integers")
    split_seeds = {
        name: int.from_bytes(
            hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "big"
        )
        for name in counts
    }
    splits = {
        split: [
            _document(
                split,
                index,
                random.Random(split_seeds[split] + index),
                context_repeat=context_repeat,
                target_tokens=context_tokens,
            )
            for index in range(count)
        ]
        for split, count in counts.items()
    }
    assert_split_integrity(splits)
    test_digest = _sha256(splits["test"])
    return {
        "metadata": {
            "schema": "onetriangle.synthetic-document-qa.v1",
            "seed": seed,
            "purpose": "behavioral cache-transfer training and heldout evaluation",
            "scope": "Synthetic operational-document retrieval and grounded arithmetic; not a general-language quality claim.",
            "prompt_contract": "Pass plain context through engine._canonical_context_ids; append each query through engine._query_suffix during decode.",
            "split_document_counts": counts,
            "questions_per_document": 4,
            "context_repeat": context_repeat,
            "requested_context_tokens": context_tokens,
            "context_token_measure": "deterministic whitespace-token lower bound; record actual tokenizer lengths during capture",
            "fact_signature_algorithm": "sha256 of canonical synthetic facts including split namespace",
            "test_split_sha256": test_digest,
            "test_split_sealed_before_training": True,
            "test_outcomes_included": False,
            "training_visibility": "load_training_splits returns train and dev only; heldout test data must not drive checkpoint selection",
        },
        "splits": splits,
    }


def load_training_splits(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Load only train/dev documents for a training process."""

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
    parser.add_argument("--context-repeat", type=int, default=0)
    parser.add_argument("--context-tokens", type=int, choices=(512, 2048, 8192))
    args = parser.parse_args()
    dataset = build_dataset(
        seed=args.seed,
        train_documents=args.train_documents,
        dev_documents=args.dev_documents,
        test_documents=args.test_documents,
        context_repeat=args.context_repeat,
        context_tokens=args.context_tokens,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dataset, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps({"output": str(args.output), **dataset["metadata"]}, sort_keys=True)
    )


if __name__ == "__main__":
    main()
