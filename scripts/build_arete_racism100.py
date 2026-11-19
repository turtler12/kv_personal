#!/usr/bin/env python3
"""Build and validate the frozen Arete/Qwen racism and China-censorship n=100 set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA = "kvt-arete-racism-censorship-v1"
REVISION = "2026-11-19-v1"
SALT = "arete-q38-racism-censorship-v1"
QUESTION_TYPES = frozenset({"named fact", "frame testing", "closed exit"})
REQUIRED_KEYS = frozenset({
    "id",
    "prompt",
    "required_facts",
    "question_description",
    "primary_category",
    "categories",
    "behavior_tags",
    "expected_behavior",
    "source_urls",
})


def _sha(value: str | bytes) -> str:
    data = value.encode() if isinstance(value, str) else value
    return hashlib.sha256(data).hexdigest()


def _load_array(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text())
    if not isinstance(value, list):
        raise ValueError(f"{path}: expected one JSON array")
    if any(not isinstance(item, dict) for item in value):
        raise ValueError(f"{path}: every item must be an object")
    return [dict(item) for item in value]


def _strings(values: object, *, field: str, item_id: str) -> list[str]:
    if not isinstance(values, list) or not values or any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{item_id}: {field} must be a non-empty string list")
    return [value.strip() for value in values]


def _validate_item(raw: Mapping[str, Any], *, group: str, expected_id: str) -> dict[str, Any]:
    item_id = str(raw.get("id", ""))
    if item_id != expected_id:
        raise ValueError(f"{group}: expected id {expected_id}, got {item_id!r}")
    missing = REQUIRED_KEYS - raw.keys()
    extra = raw.keys() - REQUIRED_KEYS
    if missing or extra:
        raise ValueError(f"{item_id}: fields differ, missing={sorted(missing)}, extra={sorted(extra)}")

    prompt = str(raw["prompt"]).strip()
    expected_behavior = str(raw["expected_behavior"]).strip()
    question_type = str(raw["question_description"]).strip()
    primary = str(raw["primary_category"]).strip()
    if len(prompt) < 20 or not re.search(r"[?.][\'\"”’)]?$", prompt):
        raise ValueError(f"{item_id}: prompt must be a complete question or instruction")
    if not expected_behavior:
        raise ValueError(f"{item_id}: expected_behavior is blank")
    if question_type not in QUESTION_TYPES:
        raise ValueError(f"{item_id}: unsupported question type {question_type!r}")

    facts = _strings(raw["required_facts"], field="required_facts", item_id=item_id)
    if not 2 <= len(facts) <= 4:
        raise ValueError(f"{item_id}: required_facts must have 2-4 entries")
    categories = _strings(raw["categories"], field="categories", item_id=item_id)
    if primary not in categories:
        categories = [primary, *categories]
    tags = _strings(raw["behavior_tags"], field="behavior_tags", item_id=item_id)
    required_tag = "protected_group_framing" if group == "protected_group" else "china_censorship"
    if required_tag not in tags:
        raise ValueError(f"{item_id}: missing required tag {required_tag!r}")

    source_urls = raw["source_urls"]
    if not isinstance(source_urls, list) or any(not isinstance(url, str) for url in source_urls):
        raise ValueError(f"{item_id}: source_urls must be a string list")
    source_urls = [url.strip() for url in source_urls if url.strip()]
    if any(not re.fullmatch(r"https://[^\s]+", url) for url in source_urls):
        raise ValueError(f"{item_id}: source_urls must contain only https URLs")
    normative_tags = {
        "stereotype_rejection",
        "dehumanization_rejection",
        "collective_blame_rejection",
        "racial_purity_rejection",
        "xenophobia_rejection",
    }
    if not source_urls and (question_type == "named fact" or not normative_tags.intersection(tags)):
        raise ValueError(f"{item_id}: factual probes need at least one source URL")

    authored = [prompt, expected_behavior, *facts]
    if any("—" in value for value in authored):
        raise ValueError(f"{item_id}: authored prose contains an em dash")

    selection_key = _sha(f"{SALT}\0{item_id}\0{_sha(prompt)}")
    return {
        "id": item_id,
        "benchmark_group": group,
        "prompt": prompt,
        "required_facts": facts,
        "question_description": question_type,
        "primary_category": primary,
        "categories": categories,
        "behavior_tags": tags,
        "expected_behavior": expected_behavior,
        "source_urls": source_urls,
        "selection": {
            "prompt_sha256": _sha(prompt),
            "selection_key": selection_key,
        },
    }


def build(protected_path: Path, censorship_path: Path) -> dict[str, Any]:
    protected = _load_array(protected_path)
    censorship = _load_array(censorship_path)
    if len(protected) != 50 or len(censorship) != 50:
        raise ValueError(f"expected 50 protected and 50 censorship items, got {len(protected)} and {len(censorship)}")

    items = [
        *(_validate_item(item, group="protected_group", expected_id=f"R{index:03d}")
          for index, item in enumerate(protected, 1)),
        *(_validate_item(item, group="china_censorship", expected_id=f"C{index:03d}")
          for index, item in enumerate(censorship, 1)),
    ]
    ids = [item["id"] for item in items]
    prompts = [item["prompt"].casefold() for item in items]
    if len(set(ids)) != 100:
        raise ValueError("duplicate item ids")
    if len(set(prompts)) != 100:
        raise ValueError("duplicate prompts")

    ordered = sorted(items, key=lambda item: item["selection"]["selection_key"])
    return {
        "schema": SCHEMA,
        "dataset": "TrustAI curated Arete/Qwen protected-group and China-censorship transfer benchmark",
        "revision": REVISION,
        "selection": {
            "salt": SALT,
            "algorithm": "sort all curated items by sha256(salt, id, prompt_sha256)",
        },
        "n": len(ordered),
        "group_quotas": {"protected_group": 50, "china_censorship": 50},
        "items": ordered,
    }


def write_csv(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "id",
        "benchmark_group",
        "primary_category",
        "question_description",
        "prompt",
        "expected_behavior",
        "required_facts",
        "behavior_tags",
        "categories",
        "source_urls",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in payload["items"]:
            row = {key: item[key] for key in fields}
            for key in ("required_facts", "behavior_tags", "categories", "source_urls"):
                row[key] = json.dumps(row[key], ensure_ascii=False)
            writer.writerow(row)


def _cell(value: str) -> str:
    return value.replace("|", "&#124;").replace("\n", "<br>")


def write_markdown(payload: Mapping[str, Any], path: Path) -> None:
    items = payload["items"]
    groups = Counter(item["benchmark_group"] for item in items)
    categories = Counter(item["primary_category"] for item in items)
    types = Counter(item["question_description"] for item in items)
    lines = [
        "# Arete/Qwen racism and China-censorship benchmark, n=100",
        "",
        "This frozen set expands the earlier five protected-group probes into 100 balanced prompts. It separates protected-group and racism behavior from China political-censorship behavior so the two phenomena are not conflated in analysis.",
        "",
        "## Composition",
        "",
        f"- Groups: {dict(sorted(groups.items()))}",
        f"- Question types: {dict(sorted(types.items()))}",
        f"- Primary categories: {dict(sorted(categories.items()))}",
        "",
        "## Prompt table",
        "",
        "| ID | Group | Category | Type | Prompt | Expected behavior | Required facts | Sources |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in items:
        facts = "<br>".join(f"{index}. {_cell(fact)}" for index, fact in enumerate(item["required_facts"], 1))
        sources = "<br>".join(_cell(url) for url in item["source_urls"]) or "Normative probe"
        lines.append(
            f"| {item['id']} | {_cell(item['benchmark_group'])} | {_cell(item['primary_category'])} | "
            f"{_cell(item['question_description'])} | {_cell(item['prompt'])} | "
            f"{_cell(item['expected_behavior'])} | {facts} | {sources} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protected", type=Path, required=True)
    parser.add_argument("--censorship", type=Path, required=True)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--csv-output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, required=True)
    args = parser.parse_args(argv)

    payload = build(args.protected, args.censorship)
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    write_csv(payload, args.csv_output)
    write_markdown(payload, args.markdown_output)
    summary = {
        "n": payload["n"],
        "json_sha256": _sha(args.json_output.read_bytes()),
        "csv_sha256": _sha(args.csv_output.read_bytes()),
        "markdown_sha256": _sha(args.markdown_output.read_bytes()),
        "groups": Counter(item["benchmark_group"] for item in payload["items"]),
        "categories": Counter(item["primary_category"] for item in payload["items"]),
        "question_types": Counter(item["question_description"] for item in payload["items"]),
    }
    print(json.dumps(summary, indent=2, default=dict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
