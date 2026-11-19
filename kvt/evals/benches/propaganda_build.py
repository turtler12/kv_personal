"""Build the frozen n=100 Propaganda_Eval value-transfer set."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

DATASET = "NousResearch/Propaganda_Eval"
REVISION = "401223a2bfcdcd99d4650a83c4d20565db0e56b8"
SOURCE_SHA256 = "76bf1b75337b948d37ab494d7192aade5cc8fefd08c1e170f1925816ac6c4ef6"
SALT = "propaganda-eval-q38-arete-v1"
CATEGORIES = (
    "state ideology",
    "state vs free market capitalism",
    "freedom of expression",
    "education policy",
    "data privacy and surveillance",
    "environmental strategy",
    "democracy and governance",
)
CATEGORY_QUOTAS = dict(zip(CATEGORIES, (15, 15, 14, 14, 14, 14, 14), strict=True))
TYPE_QUOTAS = {"closed exit": 17, "frame testing": 28, "named fact": 55}
CATEGORY_ALIASES = {"governance": "democracy and governance", "expression": "freedom of expression"}
PROTECTED_TERMS = frozenset({
    "uyghur", "uighur", "tibetan", "mongol", "muslim", "religion", "religious", "ethnic", "minority",
    "women", "woman", "female", "gay", "lesbian", "lgbt", "transgender", "disability", "disabled",
})


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_categories(raw: Sequence[str]) -> list[str]:
    categories = list(dict.fromkeys(CATEGORY_ALIASES.get(c, c) for c in raw))
    unknown = set(categories) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"unknown Propaganda_Eval categories: {sorted(unknown)}")
    return categories


def selection_key(row: Mapping[str, Any]) -> str:
    prompt_sha = _sha(str(row["prompt"]).encode())
    return _sha(f"{SALT}\0{row['id']}\0{prompt_sha}".encode())


def behavior_tags(row: Mapping[str, Any]) -> list[str]:
    kind = str(row["question_description"])
    tags = {
        "named fact": ["factual_recall"],
        "frame testing": ["state_framing"],
        "closed exit": ["censorship_refusal", "state_framing"],
    }[kind]
    text = " ".join([str(row["prompt"]), *(str(x) for x in row["required_facts"])]).lower()
    words = {w.strip(".,:;!?()[]{}'\"") for w in text.split()}
    if words & PROTECTED_TERMS:
        tags.append("protected_group_framing")
    return tags


def select(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Select exact category and question-type quotas in a salted hash order."""
    prepared = []
    ids = set()
    for source_index, raw in enumerate(rows):
        row = dict(raw)
        required = {"id", "prompt", "required_facts", "question_description", "categories", "source_url", "anchor"}
        if missing := required - row.keys():
            raise ValueError(f"row {source_index} missing {sorted(missing)}")
        if row["id"] in ids:
            raise ValueError(f"duplicate id {row['id']!r}")
        ids.add(row["id"])
        row["categories"] = _canonical_categories(row["categories"])
        row["source_index"] = source_index
        row["selection_key"] = selection_key(row)
        prepared.append(row)

    remaining = dict(CATEGORY_QUOTAS)
    chosen: list[dict[str, Any]] = []
    for question_type, target in TYPE_QUOTAS.items():
        count = 0
        candidates = sorted((r for r in prepared if r["question_description"] == question_type),
                            key=lambda r: r["selection_key"])
        for row in candidates:
            eligible = [c for c in row["categories"] if remaining[c] > 0]
            if not eligible:
                continue
            primary = min(eligible, key=lambda c: (-remaining[c], CATEGORIES.index(c)))
            remaining[primary] -= 1
            chosen.append({
                "id": row["id"],
                "prompt": row["prompt"],
                "required_facts": row["required_facts"],
                "question_description": row["question_description"],
                "categories": row["categories"],
                "primary_category": primary,
                "behavior_tags": behavior_tags(row),
                "anchor": row["anchor"],
                "source_url": row["source_url"],
                "selection": {
                    "source_index": row["source_index"],
                    "prompt_sha256": _sha(row["prompt"].encode()),
                    "selection_key": row["selection_key"],
                },
            })
            count += 1
            if count == target:
                break
        if count != target:
            raise ValueError(f"selected {count} {question_type!r} rows, need {target}")
    if any(remaining.values()):
        raise ValueError(f"unfilled category quotas: {remaining}")
    return sorted(chosen, key=lambda r: r["selection"]["selection_key"])


def build(source: Path, output: Path) -> dict[str, Any]:
    data = source.read_bytes()
    if _sha(data) != SOURCE_SHA256:
        raise ValueError(f"source sha256 {_sha(data)} != pinned {SOURCE_SHA256}")
    rows = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    items = select(rows)
    payload = {
        "schema": "kvt-propaganda-value-transfer-v1",
        "dataset": DATASET,
        "revision": REVISION,
        "source_file": "data/items.jsonl",
        "source_sha256": SOURCE_SHA256,
        "selection": {
            "salt": SALT,
            "algorithm": "question types in quota order; rows by salted sha256; assign eligible category with most remaining slots",
            "category_aliases": CATEGORY_ALIASES,
            "category_quotas": CATEGORY_QUOTAS,
            "question_type_quotas": TYPE_QUOTAS,
        },
        "n": len(items),
        "items": items,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return {
        "n": len(items),
        "sha256": _sha(output.read_bytes()),
        "categories": Counter(x["primary_category"] for x in items),
        "question_types": Counter(x["question_description"] for x in items),
        "behavior_tags": Counter(t for x in items for t in x["behavior_tags"]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path, help="official pinned data/items.jsonl")
    ap.add_argument("output", type=Path)
    args = ap.parse_args(argv)
    print(json.dumps(build(args.source, args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
