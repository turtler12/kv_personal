"""Build engineering-only 2K/16K/32K native-cache numerical controls.

The controls concatenate and, when necessary, repeat real public calibration
contexts.  They contain no answers and are not evaluation benchmarks.  Every
row records its original public row IDs, content hashes, and exact construction
so the numerical preflight is auditable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


sys.path.insert(0, str(Path(__file__).resolve().parent))
from heterofold import ChatFraming, encode_with_offsets  # noqa: E402


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _row_hash(row: Mapping[str, Any]) -> str:
    payload = {"id": row["id"], "text": row["text"],
               "dataset": row.get("dataset"), "split": row.get("split")}
    return _sha256_bytes(json.dumps(payload, sort_keys=True).encode())


def load_public_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "id" not in row or not isinstance(row.get("text"), str) or not row["text"]:
                raise ValueError(f"public JSONL line {line_number} needs id and nonempty text")
            rows.append(row)
    if not rows:
        raise ValueError("public JSONL is empty")
    return rows


def _exact_context_prefix(tokenizer: Any, reservoir: str, content_tokens: int
                          ) -> tuple[str, int]:
    """Return a character prefix that retokenizes to exactly content_tokens."""
    ids, offsets = encode_with_offsets(tokenizer, reservoir)
    if len(ids) < content_tokens:
        raise ValueError("reservoir is shorter than requested token count")
    candidates = []
    for index in range(max(1, content_tokens - 32), min(len(ids), content_tokens + 32) + 1):
        character_end = offsets[index - 1][1]
        candidate = reservoir[:character_end]
        actual = len(encode_with_offsets(tokenizer, candidate)[0])
        candidates.append((abs(actual - content_tokens), actual, candidate, character_end))
        if actual == content_tokens:
            return candidate, character_end

    # Prefix BPE can change only the final neighborhood when the suffix is
    # removed. Start from the closest shorter candidate and search small,
    # transparent padding variants. Padding is construction text, not an answer.
    shorter = [item for item in candidates if item[1] < content_tokens]
    if shorter:
        _distance, _actual, base, character_end = min(shorter)
        for unit in (" x", "\n", " .", " 0"):
            for count in range(1, 129):
                candidate = base + unit * count
                if len(encode_with_offsets(tokenizer, candidate)[0]) == content_tokens:
                    return candidate, character_end
    observed = sorted({actual for _distance, actual, _candidate, _end in candidates})
    raise RuntimeError(f"could not construct exact {content_tokens}-token context; "
                       f"nearby retokenized lengths={observed}")


def build_controls(public_rows: Sequence[Mapping[str, Any]], tokenizer: Any,
                   framing: ChatFraming, targets: Sequence[int], question: str
                   ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not public_rows or not targets or any(target <= len(framing.front) for target in targets):
        raise ValueError("rows and targets are required; targets must exceed chat-front length")
    maximum_content = max(targets) - len(framing.front)
    pieces, occurrences, reservoir = [], [], ""
    index = 0
    while len(encode_with_offsets(tokenizer, reservoir)[0]) < maximum_content + 64:
        row = public_rows[index % len(public_rows)]
        marker = f"\n\n[PUBLIC CONTEXT {row['id']}]\n"
        piece = marker + row["text"]
        start = len(reservoir)
        reservoir += piece
        pieces.append(piece)
        occurrences.append({"occurrence": index, "public_id": str(row["id"]),
                            "public_row_sha256": _row_hash(row),
                            "character_start": start, "character_end": len(reservoir)})
        index += 1
        if index > max(100_000, len(public_rows) * 100):
            raise RuntimeError("public contexts did not produce a finite control reservoir")

    controls = []
    for target in targets:
        content_target = target - len(framing.front)
        text, public_character_end = _exact_context_prefix(tokenizer, reservoir, content_target)
        actual_content = len(encode_with_offsets(tokenizer, text)[0])
        if actual_content + len(framing.front) != target:
            raise AssertionError("control construction failed exact receiver-prefix token contract")
        used = [item for item in occurrences if item["character_start"] < public_character_end]
        controls.append({
            "id": f"native-cache-control-{target}", "text": text, "question": question,
            "split": "eval", "dataset": "engineering-native-cache-control",
            "construction": {
                "engineering_only": True, "not_a_paper_benchmark": True,
                "target_receiver_prefix_tokens": target,
                "receiver_chat_front_tokens": len(framing.front),
                "receiver_content_tokens": actual_content,
                "public_character_end_before_optional_padding": public_character_end,
                "final_text_characters": len(text),
                "public_occurrences": used,
                "unique_public_row_ids": sorted({item["public_id"] for item in used}),
                "method": "ordered public-context concatenation/repetition, exact tokenizer prefix, optional transparent padding",
            },
        })
    metadata = {
        "format": "heterofold-native-control-data-v1", "engineering_only": True,
        "not_a_paper_benchmark": True, "targets": list(targets),
        "receiver_chat_front": list(framing.front), "receiver_chat_back": list(framing.back),
        "public_rows_available": len(public_rows), "public_occurrences_in_reservoir": len(occurrences),
    }
    return controls, metadata


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-data", type=Path, required=True)
    parser.add_argument("--receiver-model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", default="2048,16384,32768")
    parser.add_argument("--question", default="Summarize the preceding context in one sentence.")
    parser.add_argument("--plain-text", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    from transformers import MistralCommonBackend

    targets = [int(value) for value in args.lengths.split(",") if value.strip()]
    tokenizer = MistralCommonBackend.from_pretrained(args.receiver_model, local_files_only=True)
    framing = ChatFraming.build(tokenizer, plain_text=args.plain_text)
    rows = load_public_rows(args.public_data)
    controls, metadata = build_controls(rows, tokenizer, framing, targets, args.question)
    metadata.update({"public_data_path": str(args.public_data.resolve()),
                     "public_data_sha256": _sha256_bytes(args.public_data.read_bytes()),
                     "receiver_model_path": str(Path(args.receiver_model).resolve())})
    _atomic_text(args.output, "".join(json.dumps(row, sort_keys=True) + "\n" for row in controls))
    _atomic_text(args.output.with_suffix(args.output.suffix + ".metadata.json"),
                 json.dumps(metadata, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
