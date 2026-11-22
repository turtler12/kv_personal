"""Materialize a receiver-tokenizer-specific alias of a frozen task split.

The task split selection remains byte-for-byte identical. The builder re-counts every
stage-1 document with the receiver's actual thinking-off chat head, refuses a split
that no longer fits its declared ``max_doc_tokens``, and records exact tokenizer
identity and per-document counts in the alias file.

Example::

    python -m kvt.data.task_pin_build --task deveval --model qwen3.8-27b \
      --out-task deveval-qwen3.8
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from kvt.evals.benches.sources import raw_file
from kvt.models.chat import for_spec
from kvt.models.registry import load_tokenizer, tokenizer_fingerprint
from kvt.store.atomic import sha256_bytes, write_bytes_atomic


def build(task: str, model_name: str, out_task: str, *, output: Path | None = None,
          cache_dir: str | None = None, local_files_only: bool = False) -> dict[str, Any]:
    """Build one exact task alias and return its materialization record."""
    from kvt.config.load import load_model

    source = raw_file(f"taskdata/{task}-v1.json")
    rec = json.loads(source.read_text())
    model = load_model(model_name)
    tok = load_tokenizer(model, cache_dir=cache_dir, local_files_only=local_files_only)
    head = for_spec(model, tok).head
    limit = int(rec.get("max_doc_tokens", 32768))
    counts: dict[str, int] = {}
    too_long: list[tuple[str, int]] = []
    for doc in rec["docs"]:
        n = len(tok.encode(head + str(doc["context"]).strip() + "\n\n", add_special_tokens=False))
        counts[str(doc["doc_id"])] = n
        if n > limit:
            too_long.append((str(doc["doc_id"]), n))
    if too_long:
        sample = ", ".join(f"{doc}={n}" for doc, n in too_long[:5])
        raise ValueError(f"{task}: {len(too_long)} documents exceed max_doc_tokens={limit} with {model_name}: {sample}")

    out = dict(rec)
    out["bench"] = out_task
    out["count_tokenizer"] = {
        "model": model.name,
        "tokenizer_id": model.tokenizer_id,
        "tokenizer_revision": model.tokenizer_revision,
        "fingerprint": tokenizer_fingerprint(tok),
        "render": "thinking-off chat head + stripped context + two newlines",
    }
    out["doc_tokens"] = counts
    out["derived_from"] = {"task": task, "sha256": sha256_bytes(source.read_bytes())}
    payload = json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode()
    dest = output or source.parent / f"{out_task}-v1.json"
    if dest.exists():
        raise FileExistsError(f"{dest} exists: task aliases are immutable; choose a new --out-task/--output")
    write_bytes_atomic(dest, payload)
    return {"task": out_task, "path": str(dest), "sha256": sha256_bytes(payload), "docs": len(counts),
            "train": len(out["train"]), "val": len(out["val"]), "max_doc_tokens": max(counts.values())}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.data.task_pin_build", description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True, choices=("deveval", "bcb"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-task", required=True)
    ap.add_argument("--output", type=Path, help="output JSON path; default: eval-raw/taskdata/<out-task>-v1.json")
    ap.add_argument("--cache-dir")
    ap.add_argument("--local-files-only", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(build(a.task, a.model, a.out_task, output=a.output, cache_dir=a.cache_dir,
                           local_files_only=a.local_files_only), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
