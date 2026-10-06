#!/usr/bin/env python3
"""Streaming, content-free census for pinned Nemotron v2 JSONL files."""
import argparse
import json
from collections import Counter
from pathlib import Path


LENGTH_BOUNDS = (128, 512, 2048, 8192, 16384, 32768, 65536)
MULTI_HISTORY_BOUNDS = (2048, 8192, 16384, 32768)


def bucket(length, bounds):
    for bound in bounds:
        if length < bound:
            return f"<{bound}"
    return f">={bounds[-1]}"


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def text_length(message):
    if not isinstance(message, dict):
        return 0
    return sum(
        len(value)
        for key in ("content", "reasoning_content")
        if isinstance((value := message.get(key)), str)
    )


def content_length(message):
    value = message.get("content") if isinstance(message, dict) else None
    return len(value) if isinstance(value, str) else 0


def reasoning_length(message):
    value = message.get("reasoning_content") if isinstance(message, dict) else None
    return len(value) if isinstance(value, str) else 0


def new_stats():
    return {
        "records": 0,
        "invalid_json": 0,
        "non_list_messages": 0,
        "licenses": Counter(),
        "reasoning_values": Counter(),
        "used_in_values": Counter(),
        "used_in_list_patterns": Counter(),
        "role_patterns": Counter(),
        "valid_final_user_to_assistant": 0,
        "valid_final_with_nonempty_reasoning": 0,
        "with_prior_user_to_assistant": 0,
        "all_valid_length_histograms": {
            "prior_history_chars": Counter(),
            "last_user_query_chars": Counter(),
            "final_reasoning_content_chars": Counter(),
            "final_content_chars": Counter(),
        },
        "multiturn_prior_history_chars": Counter(),
    }


def census_file(path):
    stats = new_stats()
    with Path(path).open("r", encoding="utf-8") as source:
        for line in source:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                stats["invalid_json"] += 1
                continue
            stats["records"] += 1
            stats["licenses"][canonical(record.get("license"))] += 1
            stats["reasoning_values"][canonical(record.get("reasoning"))] += 1
            used_in = record.get("used_in")
            stats["used_in_list_patterns"][canonical(used_in)] += 1
            if isinstance(used_in, list):
                for value in used_in:
                    stats["used_in_values"][canonical(value)] += 1
            else:
                stats["used_in_values"][canonical(used_in)] += 1

            messages = record.get("messages")
            if not isinstance(messages, list):
                stats["non_list_messages"] += 1
                continue
            roles = tuple(
                str(message.get("role", "<missing>")) if isinstance(message, dict) else "<non-object>"
                for message in messages
            )
            stats["role_patterns"][" > ".join(roles)] += 1
            if len(messages) < 2:
                continue
            final_user, final_assistant = messages[-2:]
            if not (
                isinstance(final_user, dict)
                and isinstance(final_assistant, dict)
                and final_user.get("role") == "user"
                and final_assistant.get("role") == "assistant"
            ):
                continue

            stats["valid_final_user_to_assistant"] += 1
            prior_history_chars = sum(text_length(message) for message in messages[:-2])
            last_user_query_chars = content_length(final_user)
            final_reasoning_chars = reasoning_length(final_assistant)
            final_content_chars = content_length(final_assistant)
            histograms = stats["all_valid_length_histograms"]
            histograms["prior_history_chars"][bucket(prior_history_chars, LENGTH_BOUNDS)] += 1
            histograms["last_user_query_chars"][bucket(last_user_query_chars, LENGTH_BOUNDS)] += 1
            histograms["final_reasoning_content_chars"][bucket(final_reasoning_chars, LENGTH_BOUNDS)] += 1
            histograms["final_content_chars"][bucket(final_content_chars, LENGTH_BOUNDS)] += 1
            if final_reasoning_chars > 0:
                stats["valid_final_with_nonempty_reasoning"] += 1

            earlier_exchange = any(
                isinstance(messages[index], dict)
                and isinstance(messages[index + 1], dict)
                and messages[index].get("role") == "user"
                and messages[index + 1].get("role") == "assistant"
                for index in range(len(messages) - 3)
            )
            if earlier_exchange:
                stats["with_prior_user_to_assistant"] += 1
                stats["multiturn_prior_history_chars"][bucket(prior_history_chars, MULTI_HISTORY_BOUNDS)] += 1
    return stats


def jsonify(value):
    if isinstance(value, Counter):
        return dict(sorted(value.items()))
    if isinstance(value, dict):
        return {key: jsonify(nested) for key, nested in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    report = {
        "definitions": {
            "valid_final_user_to_assistant": "The last two messages are a user message followed immediately by an assistant message.",
            "prior_user_to_assistant_exchange": "At least one adjacent user, assistant pair occurs before the terminal user, assistant pair.",
            "prior_history_chars": "Character count of content plus reasoning_content in all messages before the terminal user message, including any system message.",
            "length_bucket_boundary": "Buckets use a strict less-than upper boundary, with the final bucket greater than or equal to its label boundary."
        },
        "files": {str(path): jsonify(census_file(path)) for path in args.files},
    }
    Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
