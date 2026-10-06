#!/usr/bin/env python3
"""Emit field-only schema evidence from the first few JSONL records; never emit content."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def type_name(value):
    return type(value).__name__


def inspect(path: Path, limit: int = 3):
    top_types = defaultdict(set)
    message_types = defaultdict(set)
    roles = Counter()
    final_assistant_types = defaultdict(set)
    final_assistant_reasoning_present = []
    read = 0
    with path.open("r", encoding="utf-8") as records:
        for line in records:
            record = json.loads(line)
            read += 1
            for key, value in record.items():
                top_types[key].add(type_name(value))
            messages = record.get("messages")
            if isinstance(messages, list):
                for message in messages:
                    if isinstance(message, dict):
                        roles[str(message.get("role", "<missing>"))] += 1
                        for key, value in message.items():
                            message_types[key].add(type_name(value))
                final_assistant = next(
                    (m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "assistant"),
                    None,
                )
                if final_assistant is not None:
                    for key, value in final_assistant.items():
                        final_assistant_types[key].add(type_name(value))
                    final_assistant_reasoning_present.append("reasoning_content" in final_assistant)
            if read >= limit:
                break
    return {
        "path": str(path),
        "records_inspected": read,
        "top_level_field_types": {key: sorted(values) for key, values in sorted(top_types.items())},
        "message_field_types": {key: sorted(values) for key, values in sorted(message_types.items())},
        "message_role_counts_in_inspected_records": dict(sorted(roles.items())),
        "final_assistant_field_types": {key: sorted(values) for key, values in sorted(final_assistant_types.items())},
        "final_assistant_has_reasoning_content": final_assistant_reasoning_present,
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: inspect_pinned_schema.py FILE LIMIT")
    print(json.dumps(inspect(Path(sys.argv[1]), int(sys.argv[2])), sort_keys=True, indent=2))
