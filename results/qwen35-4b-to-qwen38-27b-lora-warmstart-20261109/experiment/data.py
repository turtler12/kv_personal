"""Generate a deterministic exact-match symbolic task using only stdlib."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SYMBOLS = tuple("ABCDEFGHJKLMNPQRSTUVWXYZ")


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def make_example(index: int, seed: int) -> dict[str, object]:
    """Create one independent affine-code problem, stable across Python versions."""
    digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
    a = (digest[0] % 12) * 2 + 1
    b = digest[1] % 97
    values = [int.from_bytes(digest[2 + 2 * i : 4 + 2 * i], "big") % 97 for i in range(6)]
    encoded = [((a * value + b) % 97) for value in values]
    labels = SYMBOLS[: len(values)]
    facts = ", ".join(f"{label}={value:02d}" for label, value in zip(labels, encoded))
    query_order = tuple(reversed(labels[1:5]))
    expected = "-".join(f"{encoded[labels.index(label)]:02d}" for label in query_order)
    prompt = (
        "Exact code task. Copy the requested encoded values exactly. "
        f"Table: {facts}. Query: {' '.join(query_order)}. "
        "Answer with four two-digit numbers joined by hyphens and no other text."
    )
    return {
        "id": f"case-{index:06d}",
        "prompt": prompt,
        "answer": expected,
        "metadata": {"a": a, "b": b, "raw": values, "query": query_order},
    }


def generate(output_dir: Path, train_size: int, heldout_size: int, seed: int) -> dict[str, object]:
    if train_size <= 0 or heldout_size <= 0:
        raise ValueError("split sizes must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": (0, train_size), "heldout": (train_size, train_size + heldout_size)}
    files: dict[str, str] = {}
    for name, (start, stop) in splits.items():
        path = output_dir / f"{name}.jsonl"
        text = "".join(canonical_json(make_example(i, seed)) + "\n" for i in range(start, stop))
        path.write_text(text, encoding="utf-8")
        files[path.name] = hashlib.sha256(text.encode()).hexdigest()
    manifest = {
        "schema": "qwen-warmstart-data.v1",
        "generator": "sha256-indexed-affine-code",
        "seed": seed,
        "train_size": train_size,
        "heldout_size": heldout_size,
        "files": files,
    }
    (output_dir / "manifest.json").write_text(canonical_json(manifest) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=2048)
    parser.add_argument("--heldout-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261109)
    args = parser.parse_args()
    print(canonical_json(generate(args.output_dir, args.train_size, args.heldout_size, args.seed)))


if __name__ == "__main__":
    main()

