#!/usr/bin/env python3
"""Generate the broad-vocabulary operational QA corpus used by Cache Studio.

Version 3 deliberately shares names, service tokens, and document styles across
train/dev/test.  Split isolation comes from unique record IDs and fact
combinations, avoiding the artificial lexical domain shift in the earlier
synthetic corpus.  Test documents are generated and hashed, but no outcomes are
read during training or checkpoint selection.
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
DEFAULT_COUNTS = {"train": 1024, "dev": 64, "test": 128}
TARGET_LENGTHS = (256, 384, 512, 768, 1024)
FIRST_NAMES = (
    "Ari",
    "Mina",
    "Drew",
    "Nora",
    "Pia",
    "Omar",
    "Lena",
    "Toby",
    "Iris",
    "Gabe",
    "Rhea",
    "Seth",
    "June",
    "Cal",
    "Maya",
    "Theo",
)
LAST_NAMES = (
    "Bell",
    "Cho",
    "Ives",
    "Voss",
    "North",
    "Reed",
    "Frost",
    "Vale",
    "West",
    "Stone",
    "Park",
    "Lane",
    "Shah",
    "Young",
    "Costa",
    "Ng",
)
SERVICE_STEMS = (
    "amber",
    "atlas",
    "cobalt",
    "ember",
    "harbor",
    "lattice",
    "maple",
    "marble",
    "orchid",
    "quartz",
    "ripple",
    "saffron",
    "tangent",
    "thistle",
    "willow",
    "yarrow",
    "zenith",
    "birch",
    "cinder",
    "dune",
    "falcon",
    "grove",
    "helios",
    "indigo",
)
COMPONENTS = (
    "api",
    "billing",
    "catalog",
    "events",
    "gateway",
    "identity",
    "ledger",
    "metrics",
    "orders",
    "queue",
    "relay",
    "search",
    "storage",
    "worker",
)
REGIONS = ("us-west", "us-east", "eu-central", "eu-west", "ap-south", "ap-northeast")
TEMPLATES = ("change_review", "incident_handoff", "release_brief", "operations_ledger")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode()).hexdigest()


def approximate_token_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _owner(index: int, rng: random.Random) -> str:
    # Every split cycles through the same pools, while pairings vary by record.
    first = FIRST_NAMES[index % len(FIRST_NAMES)]
    last = LAST_NAMES[(index * 5 + rng.randrange(len(LAST_NAMES))) % len(LAST_NAMES)]
    return f"{first} {last}"


def _facts(
    split: str, index: int, rng: random.Random, *, distractor: int = 0
) -> dict[str, Any]:
    split_offset = {"train": 100_000, "dev": 300_000, "test": 500_000}[split]
    number = split_offset + index * 11 + distractor
    stem = SERVICE_STEMS[(index + distractor * 7) % len(SERVICE_STEMS)]
    component = COMPONENTS[(index * 3 + distractor * 5) % len(COMPONENTS)]
    nonce = rng.randrange(100_000, 999_999)
    service = f"{stem}-{component}-{number:06d}"
    route = f"RTE-{nonce:06d}-{number % 997:03d}"
    primary = 2 + rng.randrange(15)
    standby = 1 + rng.randrange(12)
    return {
        "service": service,
        "owner": _owner(index + distractor * 13, rng),
        "project": f"PRJ-{stem[:3].upper()}-{number:06d}",
        "change_id": f"CHG-{nonce:06d}-{number % 10_000:04d}",
        "rollback_revision": f"rev-{number % 10_000:04d}.{nonce % 1000:03d}",
        "route_id": route,
        "runbook_id": f"RB-{route[4:10]}-{(nonce + number) % 10_000:04d}",
        "primary_capacity": primary,
        "standby_capacity": standby,
        "region": REGIONS[(index + distractor * 2) % len(REGIONS)],
        "decision": rng.choice(
            ("approve staged rollout", "hold for verification", "proceed with canary")
        ),
    }


def _record_lines(facts: dict[str, Any], rng: random.Random) -> list[str]:
    lines = [
        f"Service {facts['service']} is tracked under project {facts['project']} in {facts['region']}.",
        f"Accountability: {facts['owner']} owns this service for the current review window.",
        f"Change control lists {facts['change_id']} and the decision is to {facts['decision']}.",
        f"Rollback configuration is pinned to {facts['rollback_revision']}.",
        f"Capacity reservation: primary={facts['primary_capacity']} units; standby={facts['standby_capacity']} units.",
        f"Incident route {facts['route_id']} resolves to runbook {facts['runbook_id']}.",
    ]
    rng.shuffle(lines)
    return lines


def _render_context(
    primary: dict[str, Any],
    distractors: list[dict[str, Any]],
    rng: random.Random,
    target_tokens: int,
) -> str:
    template = rng.choice(TEMPLATES)
    title = {
        "change_review": "Change advisory packet",
        "incident_handoff": "Incident readiness handoff",
        "release_brief": "Release operations brief",
        "operations_ledger": "Service operations ledger",
    }[template]
    blocks: list[str] = []
    for ordinal, facts in enumerate([primary, *distractors], start=1):
        heading = rng.choice(
            (
                f"Record {ordinal}: {facts['service']}",
                f"[{facts['region']}] {facts['service']}",
                f"Service entry / {facts['project']}",
            )
        )
        blocks.append(heading + "\n" + "\n".join(_record_lines(facts, rng)))
    rng.shuffle(blocks)
    context = (
        f"{title}\nPrepared for the scheduled reliability review. Fields in each service "
        "entry are authoritative only for that named service.\n\n" + "\n\n".join(blocks)
    )
    event = 0
    while approximate_token_count(context) < target_tokens:
        event += 1
        service = rng.choice([primary, *distractors])["service"]
        note = rng.choice(
            (
                "Health probes stayed within the normal envelope and required no ownership change.",
                "The observer acknowledged the dashboard sample; configuration fields above remain unchanged.",
                "Routine queue depth and retry telemetry were reviewed without opening another change request.",
                "The rehearsal completed in the stated region, and operators retained the documented routing chain.",
                "No exception altered capacity reservations, rollback configuration, or the accountable owner.",
            )
        )
        context += f"\n\nObservation {event:03d} for {service}: {note}"
    return context


def _document(split: str, index: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    primary = _facts(split, index, rng)
    distractors = [
        _facts(split, index + 20_000 + offset, rng, distractor=offset + 1)
        for offset in range(2 + rng.randrange(4))
    ]
    target_tokens = TARGET_LENGTHS[
        (index + rng.randrange(len(TARGET_LENGTHS))) % len(TARGET_LENGTHS)
    ]
    context = _render_context(primary, distractors, rng, target_tokens)
    wrong_revision = f"rev-{(index * 17 + 7001) % 10_000:04d}.{(seed + 19) % 1000:03d}"
    if wrong_revision == primary["rollback_revision"]:
        wrong_revision += "-alt"
    wrong_context = context.replace(primary["rollback_revision"], wrong_revision, 1)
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
            "answer": str(primary["primary_capacity"] + primary["standby_capacity"]),
            "category": "grounded_capacity_arithmetic",
        },
    ]
    for question in questions:
        question["query"] += (
            " Your entire response must be exactly the requested value. Do not include a sentence, label, Markdown, or explanation."
        )
    signature = _sha256({"primary": primary, "distractors": distractors})
    return {
        "id": f"{split}-document-{index + 1:05d}-{signature[:10]}",
        "context": context,
        "questions": questions,
        "fact_signature": signature,
        "control": {
            "wrong_context": wrong_context,
            "wrong_context_question0_answer": wrong_revision,
            "guarantee": "wrong_context changes only questions[0]'s answer-bearing rollback value",
        },
    }


def assert_split_integrity(splits: dict[str, list[dict[str, Any]]]) -> None:
    if set(splits) != {"train", "dev", "test"}:
        raise ValueError("splits must contain exactly train, dev, and test")
    ids: set[str] = set()
    signatures: set[str] = set()
    expected_categories = {
        "exact_identifier_copy",
        "service_owner_lookup",
        "two_hop_route_to_runbook",
        "grounded_capacity_arithmetic",
    }
    for split, documents in splits.items():
        if not documents:
            raise ValueError(f"{split} must contain documents")
        for document in documents:
            if document["id"] in ids or document["fact_signature"] in signatures:
                raise ValueError("document or fact combination leaked across splits")
            ids.add(document["id"])
            signatures.add(document["fact_signature"])
            questions = document.get("questions", [])
            if (
                len(questions) != 4
                or {item["category"] for item in questions} != expected_categories
            ):
                raise ValueError(f"{document['id']}: invalid four-question contract")
            if any(item["answer"] not in document["context"] for item in questions[:3]):
                raise ValueError(f"{document['id']}: answer is not grounded in context")
            control = document["control"]
            if control["wrong_context"] == document["context"]:
                raise ValueError("wrong_context must change question zero")
            if control["wrong_context_question0_answer"] == questions[0]["answer"]:
                raise ValueError("wrong_context question-zero answer must differ")
            if (
                control["wrong_context_question0_answer"]
                not in control["wrong_context"]
            ):
                raise ValueError("wrong_context must contain its controlled answer")
            if any(
                item["answer"] not in control["wrong_context"]
                for item in questions[1:3]
            ):
                raise ValueError("wrong_context must preserve non-Q0 answers")


def build_dataset(
    *,
    seed: int = DEFAULT_SEED,
    train_documents: int = DEFAULT_COUNTS["train"],
    dev_documents: int = DEFAULT_COUNTS["dev"],
    test_documents: int = DEFAULT_COUNTS["test"],
) -> dict[str, Any]:
    counts = {"train": train_documents, "dev": dev_documents, "test": test_documents}
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in counts.values()
    ):
        raise ValueError("split document counts must be positive integers")
    split_seeds = {
        split: int.from_bytes(
            hashlib.sha256(f"{seed}:{split}".encode()).digest()[:8], "big"
        )
        for split in counts
    }
    splits = {
        split: [
            _document(split, index, split_seeds[split] + index * 104_729)
            for index in range(count)
        ]
        for split, count in counts.items()
    }
    assert_split_integrity(splits)
    return {
        "metadata": {
            "schema": "onetriangle.synthetic-operational-qa.v3",
            "seed": seed,
            "purpose": "behavioral small-to-large cache-transfer training and heldout evaluation",
            "scope": "Synthetic operational retrieval, two-hop resolution, exact copying, and grounded arithmetic.",
            "split_document_counts": counts,
            "questions_per_document": 4,
            "shared_distribution_contract": "All splits use the same owner, service-token, region, template, and question distributions.",
            "split_isolation_contract": "Record IDs and complete fact combinations are unique across all splits.",
            "approximate_context_token_targets": list(TARGET_LENGTHS),
            "context_token_measure": "dependency-free whitespace estimate; capture records actual Qwen tokens",
            "source_evidence": {
                "kind": "fully synthetic",
                "external_or_natural_corpus_used": False,
                "description": "Operational phrasing is generated from versioned local templates; no natural corpus was sampled.",
            },
            "fact_signature_algorithm": "sha256 over canonical primary and distractor fact objects",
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
