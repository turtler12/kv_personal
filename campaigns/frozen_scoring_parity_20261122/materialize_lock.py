#!/usr/bin/env python3
"""Materialize exact item IDs and rendered prompt hashes from restored immutable data pins."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvt.pipeline.dag import load_context
from kvt.pipeline.steps import eval_items_of, pair_items_of

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"
OUT = HERE / "item-lock.json"
PIPELINE = ROOT / "configs/pipelines/qwen3.5-4b-q38-taskmaps-frozen-parity-20261122.toml"


def digest(item) -> str:
    history = [{"role": m.role, "content": m.content} for m in item.history]
    body = {"context": item.context, "question": item.question, "options": list(item.options), "history": history}
    raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def materialize(manifest_path: Path = MANIFEST, pipeline_path: Path = PIPELINE) -> dict:
    """Return the items an ordinary full eval can actually execute for the frozen pair.

    KVT eval nodes do not run the first ``n`` resolved benchmark rows. They run
    ``pair_items_of(..., n)``: the deterministic fill-order population fitting
    both pair tokenizers/windows and native endpoint gates. Locking any larger
    population would require scores for rows the pipeline never schedules.
    """
    manifest = json.loads(manifest_path.read_text())
    ctx = load_context(pipeline_path)
    if len(ctx.pipeline.jobs) != 1:
        raise RuntimeError(f"expected exactly one frozen-parity job, got {len(ctx.pipeline.jobs)}")
    job = ctx.pipeline.jobs[0]
    declared_pair = manifest.get("pair", {})
    pair = ctx.pairs[job.pair]
    if (declared_pair.get("source"), declared_pair.get("receiver")) != (pair.source, pair.receiver):
        raise RuntimeError("manifest pair does not match the executable pipeline pair")
    locked = {}
    for name, source in manifest["datasets"].items():
        eval_id = name + "@off"
        spec = ctx.evals.evals[eval_id]
        every = eval_items_of(ctx, spec, "eval")
        ids, skipped = pair_items_of(ctx, spec, job.pair, int(source["n"]))
        by_id = {item.id: item for item in every}
        items = [by_id[item_id] for item_id in ids]
        rows = [{"id": x.id, "prompt_sha256": digest(x), "doc": x.doc} for x in items]
        locked[eval_id] = {
            "n": len(rows),
            "requested_n": int(source["n"]),
            "skipped": skipped,
            "items_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "items": rows,
        }
    return {"schema_version": 2, "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "selection": {"kind": "pair_items_of", "pipeline": str(pipeline_path.relative_to(ROOT)),
                          "pair": job.pair}, "evals": locked}


def main() -> None:
    payload = materialize()
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
